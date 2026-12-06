from .normalizer import normalize_email

def register_user(email):
    return normalize_email(email)