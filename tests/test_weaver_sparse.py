import pytest

from bounded_memory.evaluation.heuristics.weaver import weaver_sparse


def test_warmup_and_irreversible_eviction_as_frames_leave_recent():
    recent = 4

    def at(clock):
        return weaver_sparse(iter(range(clock - recent + 1)))

    assert at(3) == []
    assert at(4) == at(8) == [0]
    assert at(9) == at(13) == [0, 5]
    assert at(14) == at(18) == [5, 10]
    assert at(19) == [10, 15]


def test_sampling_uses_absolute_indices_and_only_admitted_frames():
    assert weaver_sparse(iter((2, 3, 6, 7))) == []
    assert weaver_sparse(iter((2, 5, 6, 10, 11, 19))) == [5, 10]


@pytest.mark.parametrize("bad", [[-1], [0, 5, 5], [5, 0]])
def test_eligible_frames_follow_video_time(bad):
    with pytest.raises(ValueError):
        weaver_sparse(bad)
