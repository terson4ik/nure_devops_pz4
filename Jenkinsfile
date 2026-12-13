pipeline {
    agent any

    options {
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '20'))
    }

    environment {
        TAG                = "${env.BRANCH_NAME}-${env.BUILD_NUMBER}"
        MODEL_DIR          = "/opt/mlops/models/${env.BRANCH_NAME}-${env.BUILD_NUMBER}"
        ACCURACY_THRESHOLD = '0.90'
    }

    stages {
        stage('CI: build') {
            steps {
                sh 'docker build -t ml-app:$TAG .'
            }
        }

        stage('CI: test') {
            steps {
                sh 'docker run --rm ml-app:$TAG pytest -v'
            }
        }

        stage('CT: train') {
            steps {
                sh 'mkdir -p $MODEL_DIR'
                sh 'docker run --rm -v $MODEL_DIR:/model ml-app:$TAG python train.py --out /model --tag $TAG'
                sh 'ls -l $MODEL_DIR && cat $MODEL_DIR/metrics.json'
            }
        }

        stage('Quality Gate') {
            steps {
                sh 'docker run --rm -v $MODEL_DIR:/model:ro ml-app:$TAG python quality_gate.py --metrics /model/metrics.json --metric accuracy --threshold $ACCURACY_THRESHOLD'
            }
        }

        stage('CD: deploy') {
            steps {
                sh 'docker rm -f ml-app || true'
                sh 'docker run -d --name ml-app --restart unless-stopped --network mlops-net -p 8000:8000 -v $MODEL_DIR:/model:ro ml-app:$TAG'
            }
        }

        stage('CD: smoke test') {
            steps {
                sh 'sh scripts/smoke_test.sh http://ml-app:8000'
            }
        }
    }

    post {
        success {
            echo "Pipeline OK: модель ${env.MODEL_DIR}, застосунок http://localhost:8000"
        }
        failure {
            echo "Pipeline FAILED на збірці ${env.TAG}: розгортання не виконано, попередня версія (якщо була) продовжує працювати"
        }
    }
}
