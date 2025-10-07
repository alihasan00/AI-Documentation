import requests
from bs4 import BeautifulSoup


def get_page(url):
    print("Getting page...")
    resp = requests.get(url)

    if resp.status_code != 200:
        print("Something went wrong")
        exit(1)

    return resp.text


def save_page(html, name):
    file_name = name + ".txt"
    html = prepare_structured_content(html)
    with open(file_name, "w") as file:
        file.write(html)

    print("page saved")


def prepare_structured_content(html):
    soup = BeautifulSoup(html, "lxml")

    title = soup.find("title").get_text() if soup.find("title") else ""
    meta_desc = soup.find("meta", {"name": "description"})
    description = meta_desc["content"] if meta_desc else ""

    for script in soup(["script", "style"]):
        script.decompose()

    main_text = soup.get_text(separator="\n", strip=True)

    return f"Title: {title}\n\n{description}\n\n{main_text}"
