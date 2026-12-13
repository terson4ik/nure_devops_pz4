FROM jenkins/jenkins:lts
USER root
# У Debian 13 клієнт docker винесено в окремий пакет docker-cli (демон не потрібен: використовується docker.sock хоста)
RUN apt-get update \
 && apt-get install -y --no-install-recommends docker-cli curl \
 && rm -rf /var/lib/apt/lists/*
RUN jenkins-plugin-cli --plugins gitea
