import pytest

import train

# Параметри для тестів не залежать від params.json: тести перевіряють код,
# а якість моделі перевіряє quality gate між етапами CT і CD.
TEST_PARAMS = {
    "test_size": 0.25,
    "random_state": 0,
    "model": {"n_estimators": 20, "max_depth": 4},
}


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    train.run(out, params=TEST_PARAMS, tag="pytest")
    return out
