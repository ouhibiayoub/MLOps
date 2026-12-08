
import argparse
import subprocess
import sys
import shutil

from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model
)

# ==========================================
# TASK : Récupération du code GitHub
# ==========================================

@task(name="update-project-code")
def update_project_code_task():
    """Récupère la dernière version du projet depuis GitHub."""

    result = subprocess.run(
        ["git", "pull", "--ff-only", "origin", "main"],
        capture_output=True,
        text=True,
        check=True
    )

    print(result.stdout)
    print("Project code updated successfully.")
# ==========================================
# TASK 1 : Installation des dépendances
# ==========================================

@task(name="install-dependencies")
def install_dependencies():
    """Installe les dépendances du projet."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt"
        ],
        check=True
    )
    print("Dependencies installed successfully.")


# ==========================================
# TASK 2 : Préparation des données
# ==========================================

@task(name="prepare-data")
def prepare_data_task():
    """Charge et prépare les données."""
    data = prepare_data()
    print("Data prepared successfully.")
    return data


# ==========================================
# TASK 3 : Entraînement du modèle
# ==========================================

@task(name="train-model")
def train_model_task(x_train, y_train):
    """Entraîne le modèle Random Forest."""
    model = train_model(x_train, y_train)
    print("Model trained successfully.")
    return model


# ==========================================
# TASK 4 : Sauvegarde du modèle
# ==========================================

@task(name="save-model")
def save_model_task(model):
    """Sauvegarde le modèle entraîné."""
    save_model(model)
    print("Model saved successfully.")


# ==========================================
# TASK 5 : Chargement du modèle
# ==========================================

@task(name="load-model")
def load_model_task():
    """Charge le modèle sauvegardé."""
    model = load_model()
    print("Model loaded successfully.")
    return model


# ==========================================
# TASK 6 : Évaluation du modèle
# ==========================================

@task(name="evaluate-model")
def evaluate_model_task(model, x_test, y_test):
    """Évalue le modèle avec Accuracy."""
    accuracy = evaluate_model(model, x_test, y_test)
    print(f"Model accuracy: {accuracy}")
    return accuracy


# ==========================================
# TASK 7 : Prédiction
# ==========================================

@task(name="predict-model")
def predict_model_task(model, x_test):
    """Effectue des prédictions sur les données de test."""
    predictions = model.predict(x_test)
    print("First 10 predictions:")
    print(predictions[:10])
    return predictions


# ==========================================
# TASK 8 : Nettoyage
# ==========================================

@task(name="clean-project")
def clean_project_task():
    """Supprime les fichiers temporaires Python."""
    folders_to_clean = [
        "__pycache__",
        ".pytest_cache"
    ]

    for folder in folders_to_clean:
        path = Path(folder)

        if path.exists():
            shutil.rmtree(path)
            print(f"{folder} removed.")

    print("Project cleanup completed.")

# ==========================================
# TASK 9 : Lancement de l'API FastAPI
# ==========================================

@task(name="start-fastapi")
def start_api_task():
    """Lance le serveur FastAPI avec Uvicorn."""

    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--reload",
            "--host",
            "0.0.0.0",
            "--port",
            "8001"
        ],
        check=True
    )

# ==========================================
# FLOW 1 : ALL
# ==========================================

@flow(name="all")
def all_flow():
    """Récupère le code, prépare, entraîne, sauvegarde et évalue."""

    update_project_code_task()

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)

    accuracy = evaluate_model_task(model, x_test, y_test)

    return accuracy

# ==========================================
# FLOW 2 : TRAIN
# ==========================================

@flow(name="train")
def train_flow():
    """Prépare les données, entraîne et sauvegarde le modèle."""

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = train_model_task(x_train, y_train)

    save_model_task(model)

    return model


# ==========================================
# FLOW 3 : EVALUATE
# ==========================================

@flow(name="evaluate")
def evaluate_flow():
    """Charge le modèle et évalue ses performances."""

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    accuracy = evaluate_model_task(model, x_test, y_test)

    return accuracy


# ==========================================
# FLOW 4 : PREDICT
# ==========================================

@flow(name="predict")
def predict_flow():
    """Charge le modèle et effectue des prédictions."""

    x_train, x_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    predictions = predict_model_task(model, x_test)

    return predictions


# ==========================================
# FLOW 5 : INSTALL
# ==========================================

@flow(name="install")
def install_flow():
    """Installe les dépendances du projet."""

    install_dependencies()


# ==========================================
# FLOW 6 : CLEAN
# ==========================================

@flow(name="clean")
def clean_flow():
    """Nettoie les fichiers temporaires du projet."""

    clean_project_task()
# ==========================================
# FLOW 7 : CODE
# ==========================================

@flow(name="code")
def code_flow():
    """Met à jour le code depuis GitHub."""
    update_project_code_task()

# ==========================================
# FLOW 8 : API
# ==========================================

@flow(name="api")
def api_flow():
    """Lance le serveur FastAPI."""
    start_api_task()

# ==========================================
# PROGRAMME PRINCIPAL
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Prefect Machine Learning Pipeline"
    )

    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "predict",
            "install",
            "clean",
            "code",
            "api"
        ],
        required=True,
        help="Choose the flow to execute"
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow in ["train", "entrainement"]:
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "predict":
        predict_flow()

    elif args.flow == "install":
        install_flow()

    elif args.flow == "clean":
        clean_flow()

    elif args.flow == "code":
        code_flow()
    elif args.flow == "api":
        api_flow()


if __name__ == "__main__":
    main()

