from so101_rl.early_stop import EarlyStop, val_success_by_task


def metrics(reach, lift, place):
    return {
        "val-aux/so101_reach/success/mean@1": reach,
        "val-aux/so101_lift/success/mean@1": lift,
        "val-aux/so101_place/success/mean@1": place,
        "val-core/so101_place/reward/mean@1": 0.1,
        "val-aux/num_turns/mean": 12.0,
    }


def test_success_per_task_is_read_from_verl_validation_metrics():
    assert val_success_by_task(metrics(1.0, 0.95, 0.9)) == {"so101_reach": 1.0, "so101_lift": 0.95, "so101_place": 0.9}
    assert val_success_by_task(None) == {}


def test_stops_only_after_every_task_holds_the_bar_twice():
    stop = EarlyStop(0.93, patience=2)
    assert not stop.update(metrics(1.0, 1.0, 0.977))  # first pass
    assert not stop.update(metrics(1.0, 1.0, 0.92))  # one task dips: streak resets
    assert not stop.update(metrics(1.0, 0.95, 0.94))
    assert stop.update(metrics(1.0, 0.93, 0.93))


def test_no_success_metrics_never_stops():
    stop = EarlyStop(0.5, patience=1)
    assert not stop.update({"val-aux/num_turns/mean": 3.0})
