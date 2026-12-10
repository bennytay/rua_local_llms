"""ACT: Action Chunking with Transformers (Zhao et al., 2023), compact PyTorch version.

Camera images -> small CNN -> feature tokens ┐
Robot state   -> linear  -> 1 token          │
Instruction   -> one token per word         ├-> transformer encoder -> transformer decoder
Style latent z (CVAE)    -> 1 token          ┘   (chunk_size learned queries) -> action chunk

The instruction tokens let one policy do several related things ("put the red cube in
the bin", "put the blue cube in the bin"); the vocabulary is built from the training data.
Each word is its own token (word embedding + position), so attention can pick out the one
word that matters instead of seeing it diluted in an average.

During training a CVAE encoder reads the true action chunk and produces z; at test
time z = 0. At run time we predict a chunk every step and blend the overlapping
predictions (temporal ensembling), which gives smooth control.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import data as data_mod
from .base import Emit, Policy, PolicyBackend


WORDS = 16      # instruction length in words (longer ones are cut)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------------------- model
class ConvEncoder(nn.Module):
    """96x96 RGB -> (hidden, 6, 6) feature map."""

    def __init__(self, hidden: int):
        super().__init__()
        chans = [3, 32, 64, 128, hidden]
        layers = []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(8, b), nn.GELU(),
                       nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def sine_pos_2d(h: int, w: int, dim: int) -> torch.Tensor:
    """(h*w, dim) fixed 2D sine position embedding."""
    d = dim // 4
    freq = 1.0 / (10000 ** (torch.arange(d) / d))
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    ys, xs = ys.reshape(-1, 1) * freq, xs.reshape(-1, 1) * freq
    return torch.cat([ys.sin(), ys.cos(), xs.sin(), xs.cos()], dim=1)


class ACT(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, n_cams: int, cfg: dict[str, Any]):
        super().__init__()
        H = cfg["hidden"]
        self.chunk = cfg["chunk_size"]
        self.latent = cfg["latent_dim"]
        self.n_cams = n_cams

        self.backbone = ConvEncoder(H)
        self.cam_embed = nn.Parameter(torch.zeros(n_cams, H))
        self.state_in = nn.Linear(state_dim, H)
        self.latent_in = nn.Linear(self.latent, H)
        self.instr_embed = nn.Embedding(max(cfg.get("vocab_size", 1), 1) + 1, H, padding_idx=0)
        # "tokens": one encoder token per word. "mean": one averaged token (checkpoints from before).
        self.instr_mode = cfg.get("instr_mode", "mean")
        if self.instr_mode == "tokens":
            self.extra_pos = nn.Parameter(torch.zeros(2, H))
            self.word_pos = nn.Parameter(torch.randn(WORDS, H) * 0.02)
        else:
            self.extra_pos = nn.Parameter(torch.zeros(3, H))

        enc_layer = lambda: nn.TransformerEncoderLayer(H, cfg["heads"], cfg["ff"], cfg["dropout"], batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer(), cfg["enc_layers"], enable_nested_tensor=False)
        dec_layer = nn.TransformerDecoderLayer(H, cfg["heads"], cfg["ff"], cfg["dropout"], batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, cfg["dec_layers"])
        self.queries = nn.Parameter(torch.randn(self.chunk, H) * 0.02)
        self.action_out = nn.Linear(H, action_dim)

        # CVAE encoder over [CLS, state, actions...]
        self.cls = nn.Parameter(torch.zeros(1, H))
        self.vae_action_in = nn.Linear(action_dim, H)
        self.vae_state_in = nn.Linear(state_dim, H)
        self.vae_pos = nn.Parameter(torch.randn(self.chunk + 2, H) * 0.02)
        self.vae_encoder = nn.TransformerEncoder(enc_layer(), cfg["vae_layers"], enable_nested_tensor=False)
        self.vae_out = nn.Linear(H, 2 * self.latent)
        self.register_buffer("img_pos", torch.zeros(0), persistent=False)

    def _image_tokens(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B, n_cams, 3, h, w) float in [0, 1]
        B, C = images.shape[:2]
        f = self.backbone(images.flatten(0, 1))                  # (B*C, H, fh, fw)
        fh, fw = f.shape[-2:]
        if self.img_pos.numel() != fh * fw * f.shape[1]:
            self.img_pos = sine_pos_2d(fh, fw, f.shape[1]).to(f.device)
        tok = f.flatten(2).transpose(1, 2) + self.img_pos           # (B*C, fh*fw, H)
        tok = tok.view(B, C, fh * fw, -1) + self.cam_embed[None, :, None, :]
        return tok.flatten(1, 2)                                    # (B, C*fh*fw, H)

    def forward(self, images, state, words, actions=None, pad_mask=None):
        """words: (B, W) instruction word ids, 0 = padding."""
        B = state.shape[0]
        if actions is not None:
            seq = torch.cat([self.cls.expand(B, 1, -1), self.vae_state_in(state)[:, None],
                             self.vae_action_in(actions)], dim=1) + self.vae_pos
            key_pad = None
            if pad_mask is not None:
                key_pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=state.device), pad_mask], dim=1)
            h = self.vae_encoder(seq, src_key_padding_mask=key_pad)[:, 0]
            mu, logvar = self.vae_out(h).chunk(2, dim=-1)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        else:
            mu = logvar = None
            z = torch.zeros(B, self.latent, device=state.device)

        img = self._image_tokens(images)
        if self.instr_mode == "tokens":
            extra = torch.stack([self.latent_in(z), self.state_in(state)], dim=1) + self.extra_pos
            W = words.shape[1]
            wtok = self.instr_embed(words) + self.word_pos[:W]
            pad = torch.zeros(B, extra.shape[1] + W + img.shape[1], dtype=torch.bool, device=state.device)
            pad[:, extra.shape[1]:extra.shape[1] + W] = words == 0
            seq = torch.cat([extra, wtok, img], dim=1)
            memory = self.encoder(seq, src_key_padding_mask=pad)
            out = self.decoder(self.queries.expand(B, -1, -1), memory, memory_key_padding_mask=pad)
        else:
            extra = torch.stack([self.latent_in(z), self.state_in(state), self._instr(words)], dim=1) + self.extra_pos
            memory = self.encoder(torch.cat([extra, img], dim=1))
            out = self.decoder(self.queries.expand(B, -1, -1), memory)
        return self.action_out(out), mu, logvar

    def _instr(self, words: torch.Tensor) -> torch.Tensor:
        emb = self.instr_embed(words)                              # (B, W, H)
        mask = (words > 0).float().unsqueeze(-1)
        return (emb * mask).sum(1) / mask.sum(1).clamp(min=1)


def tokenize(text: str) -> list[str]:
    return [w for w in "".join(c.lower() if c.isalnum() else " " for c in text).split() if w]


def encode(text: str, vocab: dict[str, int], width: int = WORDS) -> np.ndarray:
    ids = [vocab[w] for w in tokenize(text) if w in vocab][:width]
    return np.array(ids + [0] * (width - len(ids)), dtype=np.int64)


# ---------------------------------------------------------------------- data
class EpisodeBuffer:
    """All training episodes held in memory as uint8 images + normalised arrays."""

    def __init__(self, task: str, entries: list[dict[str, Any]], cams: list[str], chunk: int):
        self.cams, self.chunk = cams, chunk
        self.eps = [data_mod.load_episode(task, e) for e in entries]
        self.instructions = [e.get("instruction", "") for e in entries]
        words = sorted({w for t in self.instructions for w in tokenize(t)})
        self.vocab = {w: i + 1 for i, w in enumerate(words)}          # 0 is padding
        self.word_ids = [encode(t, self.vocab) for t in self.instructions]
        states = np.concatenate([e["state"] for e in self.eps])
        actions = np.concatenate([e["action"] for e in self.eps])
        self.stats = {
            "state_mean": states.mean(0), "state_std": np.maximum(states.std(0), 1e-2),
            "action_mean": actions.mean(0), "action_std": np.maximum(actions.std(0), 1e-2),
        }
        self.index = [(i, t) for i, e in enumerate(self.eps) for t in range(len(e["state"]))]

    def sample(self, batch: int, rng: np.random.Generator):
        picks = rng.integers(0, len(self.index), size=batch)
        imgs, states, acts, masks, words = [], [], [], [], []
        for p in picks:
            i, t = self.index[p]
            e = self.eps[i]
            imgs.append(np.stack([e[f"images_{c}"][t] for c in self.cams]))
            states.append(e["state"][t])
            a = e["action_chunk"][t][:self.chunk] if "action_chunk" in e else e["action"][t:t + self.chunk]
            m = np.zeros(self.chunk, dtype=bool)
            if len(a) < self.chunk:
                m[len(a):] = True
                a = np.concatenate([a, np.repeat(a[-1:], self.chunk - len(a), 0)])
            acts.append(a)
            masks.append(m)
            words.append(self.word_ids[i])
        s = self.stats
        return (np.stack(imgs), (np.stack(states) - s["state_mean"]) / s["state_std"],
                (np.stack(acts) - s["action_mean"]) / s["action_std"], np.stack(masks), np.stack(words))


def augment(images: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Random shift (pad + crop) and brightness jitter, per image."""
    B, C, ch, h, w = images.shape
    x = images.flatten(0, 1)
    n = x.shape[0]
    shift = (torch.rand(n, 2, device=x.device) * 2 - 1) * (2 * pad / w)
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1
    theta[:, :, 2] = shift
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    x = x * (1 + 0.15 * (torch.rand(n, 1, 1, 1, device=x.device) - 0.5))
    return x.clamp(0, 1).view(B, C, ch, h, w)


# ------------------------------------------------------------------- backend
class ACTBackend(PolicyBackend):
    name = "act"
    label = "ACT"
    description = "Action Chunking with Transformers. Small (about 8M parameters), trains on this Mac, follows simple instructions."

    def default_config(self) -> dict[str, Any]:
        return {"steps": 4000, "batch_size": 48, "lr": 1e-4, "weight_decay": 1e-4, "chunk_size": 20,
                "hidden": 256, "heads": 8, "ff": 1024, "enc_layers": 3, "dec_layers": 3, "vae_layers": 2,
                "latent_dim": 32, "dropout": 0.1, "kl_weight": 10.0, "ensemble_m": 0.05, "instr_mode": "tokens"}

    def train(self, task, episodes, out_dir, config, init_from, emit, should_stop):
        cfg = {**self.default_config(), **config}
        cams = cfg["cameras"]
        device = pick_device()
        buf = EpisodeBuffer(task, episodes, cams, cfg["chunk_size"])
        cfg["vocab"] = buf.vocab
        cfg["vocab_size"] = len(buf.vocab)
        state_dim = buf.eps[0]["state"].shape[1]
        action_dim = buf.eps[0]["action"].shape[1]
        model = ACT(state_dim, action_dim, len(cams), cfg).to(device)
        if init_from and (init_from / "model.pt").exists():
            ck = torch.load(init_from / "model.pt", map_location=device, weights_only=False)
            same = all(ck["config"].get(k) == cfg[k] for k in ("hidden", "chunk_size", "vocab", "instr_mode"))
            if same and ck["state_dim"] == state_dim and ck["action_dim"] == action_dim:
                model.load_state_dict(ck["model"])
                emit({"type": "log", "msg": f"Fine-tuning from {init_from.name}"})
            else:
                emit({"type": "log", "msg": f"Not fine-tuning from {init_from.name} (different settings); training from scratch"})
        n_params = sum(p.numel() for p in model.parameters())
        emit({"type": "log", "msg": f"ACT: {n_params/1e6:.1f}M parameters, {len(buf.index)} samples from {len(episodes)} episodes, "
                                    f"{len(set(buf.instructions))} instruction(s), device={device}"})

        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * (0.5 * (1 + math.cos(math.pi * s / cfg["steps"]))) * 0.9 + 0.1)
        rng = np.random.default_rng(0)
        losses, t0, last = [], time.time(), {}
        model.train()
        for step in range(1, cfg["steps"] + 1):
            imgs, st, act, mask, words = buf.sample(cfg["batch_size"], rng)
            imgs = torch.from_numpy(imgs).to(device).permute(0, 1, 4, 2, 3).float() / 255.0
            imgs = augment(imgs)
            st = torch.from_numpy(st).float().to(device)
            act = torch.from_numpy(act).float().to(device)
            mask = torch.from_numpy(mask).to(device)
            words = torch.from_numpy(words).to(device)
            pred, mu, logvar = model(imgs, st, words, act, mask)
            l1 = (F.l1_loss(pred, act, reduction="none").mean(-1) * (~mask)).sum() / (~mask).sum()
            kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
            loss = l1 + cfg["kl_weight"] * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
            if step % 50 == 0 or step == cfg["steps"]:
                last = {"step": step, "loss": loss.item(), "l1": l1.item(), "kl": kl.item(),
                        "lr": sched.get_last_lr()[0], "elapsed": time.time() - t0}
                losses.append(last)
                emit({"type": "train", **last, "total": cfg["steps"]})
            if step % 1000 == 0:
                self._save(model, buf, cfg, cams, out_dir, losses)
            if should_stop():
                emit({"type": "log", "msg": f"Stopped early at step {step}"})
                break
        self._save(model, buf, cfg, cams, out_dir, losses)
        return {"final_l1": last.get("l1"), "steps": last.get("step"), "params": n_params,
                "train_seconds": time.time() - t0}

    def _save(self, model, buf, cfg, cams, out_dir: Path, losses):
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "config": cfg, "cams": cams,
                    "state_dim": buf.eps[0]["state"].shape[1], "action_dim": buf.eps[0]["action"].shape[1],
                    "stats": {k: v.tolist() for k, v in buf.stats.items()},
                    "instructions": sorted(set(buf.instructions))}, out_dir / "model.pt")
        (out_dir / "train_log.json").write_text(json.dumps(losses))

    def load(self, ckpt_dir, task_spec):
        return ACTPolicy(ckpt_dir / "model.pt")


class ACTPolicy(Policy):
    def __init__(self, path: Path):
        self.device = pick_device()
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.cfg, self.cams = ck["config"], ck["cams"]
        self.model = ACT(ck["state_dim"], ck["action_dim"], len(self.cams), self.cfg).to(self.device).eval()
        self.model.load_state_dict(ck["model"])
        self.stats = {k: np.asarray(v, dtype=np.float32) for k, v in ck["stats"].items()}
        self.chunk = self.cfg["chunk_size"]
        self.m = self.cfg.get("ensemble_m", 0.05)
        self.vocab = self.cfg.get("vocab", {})
        self.instructions = ck.get("instructions", [])
        self.reset()

    def reset(self):
        self.t = 0
        self.history: list[tuple[int, np.ndarray]] = []   # (start step, chunk of actions)

    @torch.no_grad()
    def predict_chunk(self, obs) -> np.ndarray:
        """The raw action chunk for one observation (no ensembling, no state change)."""
        s = self.stats
        imgs = np.stack([obs["images"][c] for c in self.cams])[None]
        imgs = torch.from_numpy(imgs).to(self.device).permute(0, 1, 4, 2, 3).float() / 255.0
        st = torch.from_numpy(((obs["state"] - s["state_mean"]) / s["state_std"])[None]).float().to(self.device)
        words = torch.from_numpy(encode(obs.get("instruction", ""), self.vocab)[None]).to(self.device)
        pred, _, _ = self.model(imgs, st, words)
        return pred[0].cpu().numpy() * s["action_std"] + s["action_mean"]

    @torch.no_grad()
    def act(self, obs):
        chunk = self.predict_chunk(obs)
        self.history.append((self.t, chunk))
        self.history = [(t0, c) for t0, c in self.history if self.t - t0 < self.chunk]
        preds = np.stack([c[self.t - t0] for t0, c in self.history])     # oldest first
        w = np.exp(-self.m * np.arange(len(preds)))
        self.t += 1
        return (preds * (w / w.sum())[:, None]).sum(0)
