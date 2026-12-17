import numpy as np

from src.representation import (anonymized_names, check_vocabulary_matches, fit_tfidf,
                                load_vocabulary, nonzero_features)


def test_tfidf_is_fitted_only_on_train(P):
    vec_train, _ = fit_tfidf(P["texts"]["train"])
    assert list(vec_train.get_feature_names_out()) == list(P["feature_names"])
    vec_all, _ = fit_tfidf(P["texts"]["train"] + P["texts"]["validation"])
    assert not np.allclose(vec_all.idf_, P["vectorizer"].idf_)  # alt fit -> alt IDF


def test_idf_formula_matches_manual_computation(P):
    X_bin = (P["X"]["train"] > 0).astype(int)
    df = np.asarray(X_bin.sum(axis=0)).ravel()
    n = P["X"]["train"].shape[0]
    idf_manual = np.log((1 + n) / (1 + df)) + 1  # smooth_idf=True in scikit-learn
    assert np.allclose(idf_manual, P["vectorizer"].idf_)


def test_saved_vocabulary_matches_current_fit(P):
    vocab = load_vocabulary(100)
    assert check_vocabulary_matches(P["vectorizer"], vocab)


def test_nonzero_features_map_index_to_word(P):
    names = P["feature_names"]
    x = P["X"]["validation"][0]
    text_tokens = set(P["vectorizer"].build_analyzer()(P["texts"]["validation"][0]))
    for i, word, value in nonzero_features(x, names):
        assert names[i] == word and word in text_tokens
        assert np.isclose(x[0, i], value)


def test_anonymized_names_keep_index():
    names = anonymized_names(100)
    assert names[7] == "f_007" and len(set(names)) == 100
