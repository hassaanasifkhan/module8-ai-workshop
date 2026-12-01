# Module 8 cloud submission
One Streamlit app with five selectable exercises. Original notebooks are retained in basic/, roaming/ and tower/. Use the notebook folder as working directory when running notebooks individually. The shared roaming runtime uses cached verified tariff extraction to conserve quota; the multimodal notebook supports live OCR. No secret or vector pickle is included. Only deploy the supplied fictional data if authorized.

Local: python -m pip install -r requirements.txt; python -m streamlit run app.py
Cloud: upload extracted project contents to a GitHub repository, deploy app.py from share.streamlit.io, and set the following root-level Secrets (TOML):

GOOGLE_API_KEY = "YOUR_APPROVED_KEY"
MODULE8_CHAT_MODEL = "gemini-3.1-flash-lite"
MODULE8_EMBEDDING_MODEL = "gemini-embedding-001"

Choose Python 3.12 (used in local workshop) or trainer-approved compatible version. Test each exercise. Copy actual URL into deployment_link.txt outside the repository for submission. Tower evaluation: run python tower/evaluate.py locally, review actual results before uploading results. No live API verification was performed in packaging.
