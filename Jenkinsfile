pipeline {
    agent any

    stages {

        stage('Checkout') {
            steps {
                echo 'Recuperation du projet depuis GitHub'
                checkout scm
            }
        }

        stage('Install Dependencies') {
            steps {
                echo 'Installation des dependances Python'
                sh '''
                    python3 -m venv .venv
                    .venv/bin/python -m pip install --upgrade pip
                    .venv/bin/pip install -r requirements-api.txt pytest
                '''
            }
        }

        stage('Run Tests') {
            steps {
                echo 'Execution des tests unitaires'
                sh '.venv/bin/pytest -v test_model_pipeline.py'
            }
        }

        stage('Build API Docker') {
            steps {
                echo 'Construction de l image FastAPI'
                sh 'docker build -f Dockerfile.api -t bank-churn-api:jenkins .'
            }
        }

        stage('Build Streamlit Docker') {
            steps {
                echo 'Construction de l image Streamlit'
                sh 'docker build -f Dockerfile.streamlit -t bank-churn-streamlit:jenkins .'
            }
        }
    }

    post {
        success {
            echo 'Pipeline execute avec succes !'
        }
        failure {
            echo 'Le pipeline a echoue. Verifier les logs.'
        }
    }
}
