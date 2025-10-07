from openai import OpenAI
from config.config import OPEN_AI_API_KEY
from utils.embedding import create_embedding, get_embedding
from utils.crawler import get_multiple_pages


def load_data(urls):
    content = get_multiple_pages(urls)

    for url, content in content.items():
        create_embedding(url, content)


def main():
    project_name = "elevenlabs"
    query = "what's eleven flash 2.5?"
    urls = [
        "https://elevenlabs.io/docs/quickstart",
        "https://elevenlabs.io/docs/models",
        "https://elevenlabs.io/docs/capabilities/text-to-speech",
        "https://elevenlabs.io/docs/capabilities/speech-to-text",
        "https://elevenlabs.io/docs/capabilities/text-to-dialogue",
    ]

    load_data(urls)
    client = OpenAI(api_key=OPEN_AI_API_KEY)
    chunks = get_embedding(query)

    context = "\n\n".join([chunk["content"] for chunk in chunks])

    print("\n" + "=" * 60)
    print("RELEVANT CONTEXT FOR YOUR QUERY:")
    print("=" * 60)
    print(context)
    print("=" * 60)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": f"You are a documentation specialist for {project_name}.",
            },
            {"role": "user", "content": f"Query: {query}\nContext: {context}\nAnswer:"},
        ],
    )
    print("\n\n\n\n\n\n\n")
    print(response.choices[0].message.content)
    print("\n\n\n\n\n\n")


main()
