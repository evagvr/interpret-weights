import numpy as np

from src.config import load_config
from src.data import get_texts_and_labels, make_splits, sample_fixed_documents


def test_official_sizes_and_labels(P):
    s = P["splits"]
    assert len(s["train"]) + len(s["validation"]) == 12000
    assert len(s["test"]) == 3000
    for df in s.values():
        assert set(df["starRating"]) <= {1, 2, 4, 5}
        assert (df.loc[df.starRating <= 2, "label"] == 0).all()
        assert (df.loc[df.starRating >= 4, "label"] == 1).all()


def test_splits_are_disjoint_and_stratified(P):
    s = P["splits"]
    ids = [set(df["index"]) for df in s.values()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert len(s["validation"]) == 1800
    assert abs(s["validation"]["label"].mean() - s["train"]["label"].mean()) < 0.01


def test_split_is_reproducible(P):
    again = make_splits(load_config())
    assert again["validation"]["index"].tolist() == P["splits"]["validation"]["index"].tolist()


def test_only_content_is_used_as_text(P):
    texts, y = get_texts_and_labels(P["splits"]["validation"])
    assert texts == P["splits"]["validation"]["content"].tolist()
    assert np.array_equal(y, P["splits"]["validation"]["label"].to_numpy())


def test_fixed_sample_is_balanced_and_reproducible(P):
    a = sample_fixed_documents(P["splits"]["validation"], 20, 42)
    b = sample_fixed_documents(P["splits"]["validation"], 20, 42)
    assert a.index.tolist() == b.index.tolist()
    assert a["label"].sum() == 10
