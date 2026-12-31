FROM python:3.13-slim AS engine
LABEL org.opencontainers.image.source=https://github.com/Peter-Petrik/passage-weather
LABEL org.opencontainers.image.description="Keeps exact copies of public weather records"
LABEL org.opencontainers.image.licenses=GPL-3.0-or-later
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY LICENSE .
COPY archive archive
# The numeric user is replaced at run time by the owner of the archive's folder.
USER 1000:1000
ENTRYPOINT ["python", "-m", "archive"]

# The same image with the tests in it, so that what is tested is what is published.
FROM engine AS test
USER root
COPY requirements-test.txt CHANGELOG.md ./
RUN pip install --no-cache-dir -r requirements-test.txt
COPY tests tests
USER 1000:1000
ENTRYPOINT ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]

# Left last, so that a build without a target makes the published image.
FROM engine
