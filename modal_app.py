import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "fastapi",
        "uvicorn",
        "python-multipart",
        "pydantic",
    )
    .run_commands("python -c \"from transformers import BertModel; BertModel.from_pretrained('bert-base-uncased')\"")
    .add_local_dir("models", remote_path="/app/models")
    .add_local_dir("src", remote_path="/app/src")
    .add_local_file("app.py", remote_path="/app/app.py")
    .add_local_file("index.html", remote_path="/app/index.html")
)

# Persistent cloud volume so user accounts & scan counters survive container restarts across laptop/mobile
db_volume = modal.Volume.from_name("phishguard-db", create_if_missing=True)

app = modal.App("phishguard", image=image)


@app.function(
    memory=4096,
    volumes={"/data": db_volume},
)
@modal.asgi_app()
def web():
    import os
    import sys

    os.environ["PHISHGUARD_DB_PATH"] = "/data/phishguard_users.db"
    os.chdir("/app")
    sys.path.insert(0, "/app")
    from app import app as fastapi_app

    return fastapi_app