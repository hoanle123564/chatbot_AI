def merge_entities(entities_raw):
    result = {
        "symptoms": [],
        "duration": None,
        "consultation_type": None,
        "location": None,
        "specialty": None
    }

    current_tokens = []
    current_type = None

    def flush():
        nonlocal current_tokens, current_type

        if current_tokens and current_type:
            text = " ".join(current_tokens)

            if current_type == "SYMPTOM":
                result["symptoms"].append(text)
            elif current_type == "DURATION":
                result["duration"] = text
            elif current_type == "CONSULTATION_TYPE":
                result["consultation_type"] = text
            elif current_type == "LOCATION":
                result["location"] = text
            elif current_type == "SPECIALTY":
                result["specialty"] = text

        current_tokens = []
        current_type = None

    for ent in entities_raw:
        label = ent["label"]
        token = ent["token"]

        if "-" not in label:
            continue

        prefix, ent_type = label.split("-", 1)

        if prefix == "B":
            flush()
            current_tokens = [token]
            current_type = ent_type

        elif prefix == "I" and current_type == ent_type:
            current_tokens.append(token)

        else:
            flush()

    flush()
    return result