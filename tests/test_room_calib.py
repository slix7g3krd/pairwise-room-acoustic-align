import pytest
import av.room_calib as mod

CASES = [
    ("listener_position_weight", (1,)),
    ("fractional_delay", (1,)),
    ("modal_online_update", (1,)),
    ("test_signal_gate", (1,)),
    ("multi_seat_equalize", (1,)),
    ("gain_smooth", (1,)),
    ("load_room_calib", (1,)),
    ("measure_room", (1,)),
    ("design_filter", (1,)),
    ("present_room", (1,)),
    ("validate_room", (1,)),
    ("metrics_room", (1,)),
    ("audit_room", (1,)),
    ("fallback_room", (1,)),
    ("determinism_room", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
