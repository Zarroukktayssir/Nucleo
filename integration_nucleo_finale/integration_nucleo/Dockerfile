FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn

# Le modèle entraîné (modele/) et les résultats (resultats/) sont copiés tels quels : rien n'est réentraîné.
COPY . .
RUN useradd --create-home nucleo
USER nucleo

EXPOSE 8000
# 1 worker : les explicateurs SHAP/LIME sont mis en cache en mémoire par processus.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "120", "nucleo.api:app"]
