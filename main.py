from openai import OpenAI
from config.config import OPEN_AI_API_KEY
from utils.embedding import create_embedding, get_embedding
from utils.crawler import get_page, save_page


def main():
    save_page(get_page("https://elevenlabs.io/docs/quickstart"), "elevenlabs")
    client = OpenAI(api_key=OPEN_AI_API_KEY)
    with open("elevenlabs.txt") as file:
        content = file.read()

    print(create_embedding(content))
    project_name = "elevenlabs"
    query = "give me the library for python elevenlabs"

    chunks = get_embedding(query)

    # # Extract the actual text content for context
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
