
import numpy as np
import pandas as pd
import pytest
import model_pipeline as mp

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# =====================================
# FIXTURE : Dataset de test
# =====================================

@pytest.fixture
def sample_data(tmp_path):
    """Crée un petit dataset artificiel pour les tests."""

    data = pd.DataFrame({
        "RowNumber": range(1, 31),
        "CustomerId": range(1001, 1031),
        "Surname": ["Client"] * 30,
        "CreditScore": np.random.randint(400, 850, 30),
        "Geography": ["France"] * 30,
        "Gender": ["Male", "Female"] * 15,
        "Age": np.random.randint(20, 70, 30),
        "Tenure": np.random.randint(0, 10, 30),
        "Balance": np.random.uniform(1000, 100000, 30),
        "NumOfProducts": np.random.randint(1, 4, 30),
        "HasCrCard": np.random.randint(0, 2, 30),
        "IsActiveMember": np.random.randint(0, 2, 30),
        "EstimatedSalary": np.random.uniform(20000, 150000, 30),
        "Exited": [0, 1] * 15
    })

    file_path = tmp_path / "test_data.csv"
    data.to_csv(file_path, index=False)

    return file_path


# =====================================
# TEST 1 : prepare_data()
# =====================================

def test_prepare_data_normal(sample_data, tmp_path, monkeypatch):
    """Cas normal : préparation réussie."""

    monkeypatch.chdir(tmp_path)

    x_train, x_test, y_train, y_test = mp.prepare_data(
        str(sample_data)
    )

    assert len(x_train) > 0
    assert len(x_test) > 0
    assert len(y_train) > 0
    assert len(y_test) > 0

    assert x_train.shape[1] == 9
    assert (tmp_path / "scaler.joblib").exists()


def test_prepare_data_missing_file(tmp_path):
    """Cas limite : fichier CSV inexistant."""

    with pytest.raises(FileNotFoundError):
        mp.prepare_data(str(tmp_path / "inexistant.csv"))
# =====================================
# TEST 2 : train_model()
# =====================================

def test_train_model_normal():
    """Cas normal : entraînement réussi."""

    x_train = np.random.rand(50, 5)
    y_train = np.array([0, 1] * 25)

    model = mp.train_model(x_train, y_train)

    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "predict")


def test_train_model_empty_data():
    """Cas limite : données vides."""

    x_train = np.empty((0, 5))
    y_train = np.array([])

    with pytest.raises(ValueError):
        mp.train_model(x_train, y_train)


# =====================================
# TEST 3 : evaluate_model()
# =====================================

def test_evaluate_model_normal():
    """Cas normal : évaluation réussie."""

    x_train = np.random.rand(50, 5)
    y_train = np.array([0, 1] * 25)

    model = mp.train_model(x_train, y_train)

    x_test = np.random.rand(10, 5)
    y_test = np.array([0, 1] * 5)

    accuracy = mp.evaluate_model(model, x_test, y_test)

    assert 0 <= accuracy <= 1


def test_evaluate_model_empty_data():
    """Cas limite : données de test vides."""

    model = RandomForestClassifier(n_estimators=10)
    model.fit(np.random.rand(10, 2), [0, 1] * 5)

    with pytest.raises(ValueError):
        mp.evaluate_model(model, np.empty((0, 2)), np.array([]))


# =====================================
# TEST 4 : save_model()
# =====================================

def test_save_model_normal(tmp_path):
    """Cas normal : sauvegarde réussie."""

    model = RandomForestClassifier(n_estimators=10)
    model.fit(np.random.rand(10, 2), [0, 1] * 5)

    model_path = tmp_path / "test_model.joblib"

    mp.save_model(model, str(model_path))

    assert model_path.exists()


def test_save_model_invalid_path(tmp_path):
    """Cas limite : chemin de sauvegarde inexistant."""

    model = RandomForestClassifier(n_estimators=10)

    invalid_path = tmp_path / "inexistant" / "model.joblib"

    with pytest.raises(FileNotFoundError):
        mp.save_model(model, str(invalid_path))


# =====================================
# TEST 5 : load_model()
# =====================================

def test_load_model_normal(tmp_path):
    """Cas normal : chargement réussi."""

    model = RandomForestClassifier(n_estimators=10)
    model.fit(np.random.rand(10, 2), [0, 1] * 5)

    model_path = tmp_path / "model.joblib"

    mp.save_model(model, str(model_path))

    loaded_model = mp.load_model(str(model_path))

    assert isinstance(loaded_model, RandomForestClassifier)


def test_load_model_missing_file(tmp_path):
    """Cas limite : fichier modèle inexistant."""

    with pytest.raises(FileNotFoundError):
        mp.load_model(str(tmp_path / "missing.joblib"))


# =====================================
# TEST 6 : predict()
# =====================================

def test_predict_normal(monkeypatch):
    """Cas normal : prédiction réussie."""

    model = RandomForestClassifier(n_estimators=10)
    X = np.random.rand(20, 3)
    model.fit(X, [0, 1] * 10)

    scaler = StandardScaler()
    scaler.fit(X)

    monkeypatch.setattr(mp, "load_model", lambda: model)

    features = np.random.rand(5, 3)

    predictions = mp.predict(features, scaler=scaler)

    assert len(predictions) == 5
    assert set(predictions).issubset({0, 1})


def test_predict_empty_data(monkeypatch):
    """Cas limite : prédiction avec données vides."""

    model = RandomForestClassifier(n_estimators=10)
    X = np.random.rand(20, 3)
    model.fit(X, [0, 1] * 10)

    scaler = StandardScaler()
    scaler.fit(X)

    monkeypatch.setattr(mp, "load_model", lambda: model)

    with pytest.raises(ValueError):
        mp.predict(np.empty((0, 3)), scaler=scaler)
