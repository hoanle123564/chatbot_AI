from functools import lru_cache

from infer import AIService


@lru_cache(maxsize=1)
def get_ai_service():
    """Load AI model dung mot lan khi FastAPI khoi dong."""
    return AIService(debug=False)


def predict(text):
    """Ham tien ich de API goi AI voi debug mac dinh tat."""
    return get_ai_service().predict(text, debug=False)
