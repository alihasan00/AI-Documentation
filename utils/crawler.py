import requests
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed


def fetch_single_page(url):
    """Helper function to fetch a single page"""
    try:
        print(f"Fetching: {url}")
        resp = requests.get(url, timeout=10)

        if resp.status_code != 200:
            print(f"Failed to fetch {url}: Status code {resp.status_code}")
            return url, None

        html = prepare_structured_content(resp.text)
        print(f"Successfully fetched: {url}")
        return url, html
    except Exception as e:
        print(f"Error fetching {url}: {str(e)}")
        return url, None


def prepare_structured_content(html):
    soup = BeautifulSoup(html, "lxml")

    title = soup.find("title").get_text() if soup.find("title") else ""
    meta_desc = soup.find("meta", {"name": "description"})
    description = meta_desc["content"] if meta_desc else ""

    for script in soup(["script", "style"]):
        script.decompose()

    main_text = soup.get_text(separator="\n", strip=True)

    return f"Title: {title}\n\n{description}\n\n{main_text}"


def get_multiple_pages(urls, max_workers=5):
    """
    Fetch content from multiple URLs concurrently using threads.

    Args:
        urls: List of URLs to fetch
        max_workers: Maximum number of concurrent threads (default: 5)

    Returns:
        dict: Dictionary with URLs as keys and their content as values
              Format: {url: content} or {url: None} if fetch failed
    """
    results = {}

    # Use ThreadPoolExecutor to fetch pages concurrently
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_url = {executor.submit(fetch_single_page, url): url for url in urls}

        # Collect results as they complete
        for future in as_completed(future_to_url):
            url, content = future.result()
            results[url] = content

    return results
