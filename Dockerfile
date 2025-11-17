# Utiliser l'image Python 3.12
FROM python:3.12-slim

# Définir le dossier de travail
WORKDIR /app

# Copier les fichiers du projet
COPY . .

# Installer les dépendances
RUN pip install --upgrade pip
RUN pip install -r requirements.txt

# Exposer le port Streamlit
EXPOSE 8501

# Lancer l'application Streamlit
CMD ["streamlit", "run", "appstreamlit.py", "--server.port=8501", "--server.address=0.0.0.0"]
