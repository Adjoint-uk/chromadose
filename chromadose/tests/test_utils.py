import numpy as np
import pytest

from chromadose.core.utils import extract_roi_values, roi_mean


def test_roi_including_last_pixel():
    grid = np.arange(12.).reshape(3, 4)
    assert roi_mean(grid, 2, 1, 2, 2) == 8.5


@pytest.mark.parametrize("roi", [
    (-1, 0, 1, 1), (0, -1, 1, 1), (0, 0, 0, 1), (0, 0, 1, 0),
    (0, 0, -1, 1), (0, 0, 1, -1), (3, 0, 2, 1), (0, 2, 1, 2),
])
def test_invalid_roi(roi):
    grid = np.ones((3, 4))
    with pytest.raises(ValueError) as error:
        roi_mean(grid, *roi)
    assert str(roi) in str(error.value)
    assert str(grid.shape) in str(error.value)
    with pytest.raises(ValueError, match="ROI 1") as indexed:
        extract_roi_values(grid, grid, grid, [(0, 0, 1, 1), roi])
    assert indexed.value.__cause__ is not None
