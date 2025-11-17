pipeline {
    agent any

    environment {
        PYTHON = "C:\\Users\\rayen\\AppData\\Local\\Programs\\Python\\Python312\\python.exe"
        APP_NAME = "appstreamlit"
        DOCKER_IMAGE = "streamlit_rl:latest"
        PORT = "8501"
    }

    stages {
        stage('Prepare workspace') {
            steps {
                echo 'Listing workspace files...'
                bat 'dir'
            }
        }

        stage('Install dependencies') {
            steps {
                echo 'Installing Python dependencies...'
                bat "\"${env.PYTHON}\" -m pip install --upgrade pip"
                bat "\"${env.PYTHON}\" -m pip install -r requirements.txt"
            }
        }

        stage('Run tests') {
            steps {
                echo 'Running unit tests...'
                // Assurez-vous d'avoir des tests dans test_appstreamlit.py ou similaires
                bat "\"${env.PYTHON}\" -m pytest -v"
            }
        }

        stage('Build Docker image') {
            steps {
                echo 'Building Docker image...'
                bat "docker build -t ${DOCKER_IMAGE} ."
            }
        }

        stage('Run Docker container') {
            steps {
                echo 'Running Docker container...'
                bat "docker stop ${APP_NAME} || exit 0"
                bat "docker rm ${APP_NAME} || exit 0"
                bat "docker run -d -p ${PORT}:${PORT} --name ${APP_NAME} ${DOCKER_IMAGE} streamlit run ${APP_NAME}.py --server.port ${PORT} --server.address 0.0.0.0"
            }
        }
    }

    post {
        success {
            echo "Pipeline completed successfully!"
        }
        failure {
            echo "Pipeline failed."
        }
    }
}
