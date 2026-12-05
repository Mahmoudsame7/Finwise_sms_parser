FROM python:3.14-slim

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user sms_parser_api.py sms_extraction.py title_extraction.py ./
COPY --chown=user bank_sms_dataset/transaction_model.joblib bank_sms_dataset/type_model.joblib ./bank_sms_dataset/

# Spaces expects port 7860; other hosts can override with PORT
ENV PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn sms_parser_api:app --host 0.0.0.0 --port ${PORT}"]
