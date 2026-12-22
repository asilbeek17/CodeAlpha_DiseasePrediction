import pytest

from medpredict.datasets import DISEASES, load, load_heart


@pytest.mark.parametrize("key, patients, sick", [("heart", 303, 139), ("diabetes", 768, 268), ("breast", 569, 212)])
def test_size_and_positive_class(key, patients, sick):
    x, y = load(key)
    assert x.shape == (patients, len(DISEASES[key].features))
    assert y.sum() == sick      # 212 malignant tumours, not 357 benign ones


@pytest.mark.parametrize("hospital, healthy, sick", [("hungarian", 188, 106), ("switzerland", 8, 115), ("va", 51, 149)])
def test_other_hospitals_match_the_counts_published_by_uci(hospital, healthy, sick):
    _, y = load_heart(hospital)
    assert ((y == 0).sum(), (y == 1).sum()) == (healthy, sick)


def test_zero_means_not_measured():
    x, _ = load("diabetes")
    assert x["insulin"].isna().sum() == 374
    assert x["glucose"].min() > 0
    assert (x["pregnancies"] == 0).any()    # here a zero is a real zero
    assert load_heart("switzerland")[0]["chol"].isna().all()


def test_every_code_in_the_heart_data_is_documented():
    for hospital in ("cleveland", "hungarian", "switzerland", "va"):
        x, _ = load_heart(hospital)
        for feature in DISEASES["heart"].features:
            if feature.categorical:
                assert set(x[feature.name].dropna()) <= set(feature.choices)
