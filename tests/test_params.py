import train


def test_params_are_sane():
    params = train.load_params()
    assert 0 < params["test_size"] < 1
    assert params["model"]["n_estimators"] >= 1
    assert params["model"]["max_depth"] >= 1
