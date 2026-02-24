"""
Web Integration Service for Bumblebee Voice Assistant
Web search, Wikipedia, news, and information retrieval.
"""

import os
import re
import asyncio
import aiohttp
import urllib.parse
from typing import Dict, List, Any, Optional
from bs4 import BeautifulSoup

from ..core.function_calling import register_function


class WebSearchService:
    """Web search using multiple providers."""

    def __init__(self):
        self.google_api_key = os.getenv('GOOGLE_SEARCH_API_KEY')
        self.google_search_engine_id = os.getenv('GOOGLE_SEARCH_ENGINE_ID')
        self.session = None

    async def _get_session(self):
        """Get or create aiohttp session."""
        if not self.session:
            self.session = aiohttp.ClientSession()
        return self.session

    async def search_google(self, query: str, num_results: int = 5) -> List[Dict[str, Any]]:
        """Search using Google Custom Search API."""
        if not self.google_api_key or not self.google_search_engine_id:
            raise Exception("Google Search API credentials not found")

        url = "https://www.googleapis.com/customsearch/v1"
        params = {
            "key": self.google_api_key,
            "cx": self.google_search_engine_id,
            "q": query,
            "num": num_results
        }

        session = await self._get_session()
        async with session.get(url, params=params) as response:
            if response.status == 200:
                data = await response.json()

                results = []
                for item in data.get("items", []):
                    results.append({
                        "title": item.get("title"),
                        "url": item.get("link"),
                        "snippet": item.get("snippet"),
                        "display_link": item.get("displayLink")
                    })

                return results
            else:
                error_data = await response.json()
                raise Exception(f"Google Search API error: {error_data.get('error', {}).get('message', 'Unknown error')}")

    async def search_duckduckgo(self, query: str, num_results: int = 5) -> List[Dict[str, Any]]:
        """Search using DuckDuckGo (fallback)."""
        url = "https://api.duckduckgo.com/"
        params = {
            "q": query,
            "format": "json",
            "pretty": "1",
            "no_redirect": "1"
        }

        session = await self._get_session()
        async with session.get(url, params=params) as response:
            if response.status == 200:
                data = await response.json()

                results = []

                if data.get("AbstractText"):
                    results.append({
                        "title": data.get("AbstractSource", "DuckDuckGo"),
                        "url": data.get("AbstractURL", ""),
                        "snippet": data.get("AbstractText"),
                        "display_link": "duckduckgo.com",
                        "type": "instant_answer"
                    })

                for topic in data.get("RelatedTopics", [])[:num_results-1]:
                    if isinstance(topic, dict) and "Text" in topic:
                        results.append({
                            "title": topic.get("Result", "").split(" - ")[0] if " - " in topic.get("Result", "") else "Related",
                            "url": topic.get("FirstURL", ""),
                            "snippet": topic.get("Text"),
                            "display_link": "duckduckgo.com",
                            "type": "related"
                        })

                return results
            else:
                raise Exception(f"DuckDuckGo API error: {response.status}")

    async def close(self):
        """Close the session."""
        if self.session:
            await self.session.close()


class WikipediaService:
    """Wikipedia search and article retrieval."""

    def __init__(self):
        self.base_url = "https://en.wikipedia.org/api/rest_v1"
        self.search_url = "https://en.wikipedia.org/w/api.php"

    async def search_articles(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Search Wikipedia articles."""
        params = {
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": query,
            "srlimit": limit
        }

        async with aiohttp.ClientSession() as session:
            async with session.get(self.search_url, params=params) as response:
                if response.status == 200:
                    data = await response.json()

                    results = []
                    for item in data["query"]["search"]:
                        results.append({
                            "title": item["title"],
                            "snippet": re.sub(r'<[^>]+>', '', item["snippet"]),
                            "url": f"https://en.wikipedia.org/wiki/{item['title'].replace(' ', '_')}"
                        })

                    return results
                else:
                    raise Exception(f"Wikipedia search failed: {response.status}")

    async def get_article_summary(self, title: str) -> Dict[str, Any]:
        """Get article summary from Wikipedia."""
        encoded_title = urllib.parse.quote(title.replace(" ", "_"))
        url = f"{self.base_url}/page/summary/{encoded_title}"

        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                if response.status == 200:
                    data = await response.json()
                    return {
                        "title": data.get("title"),
                        "summary": data.get("extract"),
                        "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                        "thumbnail": data.get("thumbnail", {}).get("source", "") if data.get("thumbnail") else ""
                    }
                else:
                    raise Exception(f"Wikipedia article not found: {title}")


class NewsService:
    """News aggregation service."""

    def __init__(self):
        self.newsapi_key = os.getenv('NEWSAPI_KEY')

    async def get_top_headlines(self, country: str = "us", category: str = None, limit: int = 5) -> List[Dict[str, Any]]:
        """Get top news headlines."""
        if self.newsapi_key:
            return await self._get_newsapi_headlines(country, category, limit)
        else:
            return await self._get_rss_headlines(limit)

    async def _get_newsapi_headlines(self, country: str, category: str, limit: int) -> List[Dict[str, Any]]:
        """Get headlines from NewsAPI."""
        url = "https://newsapi.org/v2/top-headlines"
        params = {
            "apiKey": self.newsapi_key,
            "country": country,
            "pageSize": limit
        }

        if category:
            params["category"] = category

        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()

                    headlines = []
                    for article in data.get("articles", []):
                        headlines.append({
                            "title": article.get("title"),
                            "description": article.get("description"),
                            "url": article.get("url"),
                            "source": article.get("source", {}).get("name"),
                            "published": article.get("publishedAt")
                        })

                    return headlines
                else:
                    raise Exception(f"News API error: {response.status}")

    async def _get_rss_headlines(self, limit: int) -> List[Dict[str, Any]]:
        """Get headlines from BBC RSS (fallback)."""
        rss_url = "http://feeds.bbci.co.uk/news/rss.xml"

        async with aiohttp.ClientSession() as session:
            async with session.get(rss_url) as response:
                if response.status == 200:
                    content = await response.text()

                    headlines = []
                    soup = BeautifulSoup(content, 'xml')

                    for item in soup.find_all('item')[:limit]:
                        headlines.append({
                            "title": item.title.text if item.title else "No title",
                            "description": item.description.text if item.description else "",
                            "url": item.link.text if item.link else "",
                            "source": "BBC News",
                            "published": item.pubDate.text if item.pubDate else ""
                        })

                    return headlines
                else:
                    raise Exception(f"RSS feed error: {response.status}")


# Global service instances
web_search = WebSearchService()
wikipedia = WikipediaService()
news_service = NewsService()


@register_function(
    name="search_web",
    description="Search the web for information",
    category="information"
)
async def search_web(query: str, num_results: int = 5) -> str:
    """Search the web and return formatted results."""
    try:
        results = []
        try:
            results = await web_search.search_google(query, num_results)
        except Exception:
            results = await web_search.search_duckduckgo(query, num_results)

        if not results:
            return f"No search results found for '{query}'"

        response = f"Search results for '{query}':\n\n"

        for i, result in enumerate(results[:num_results], 1):
            response += f"{i}. **{result['title']}**\n"
            response += f"   {result['snippet']}\n"
            if result['url']:
                response += f"   URL: {result['url']}\n"
            response += "\n"

        return response.strip()

    except Exception as e:
        return f"Search failed: {str(e)}"


@register_function(
    name="search_wikipedia",
    description="Search Wikipedia for information about a topic",
    category="information"
)
async def search_wikipedia(query: str, get_summary: bool = True) -> str:
    """Search Wikipedia and optionally get article summary."""
    try:
        articles = await wikipedia.search_articles(query, limit=3)

        if not articles:
            return f"No Wikipedia articles found for '{query}'"

        response = f"Wikipedia results for '{query}':\n\n"

        if get_summary and articles:
            try:
                summary = await wikipedia.get_article_summary(articles[0]["title"])
                response += f"**{summary['title']}**\n\n"
                response += f"{summary['summary']}\n\n"
                response += f"Read more: {summary['url']}\n\n"

                if len(articles) > 1:
                    response += "Related articles:\n"
                    for article in articles[1:]:
                        response += f"- {article['title']}: {article['url']}\n"
            except Exception:
                for i, article in enumerate(articles, 1):
                    response += f"{i}. **{article['title']}**\n"
                    response += f"   {article['snippet']}\n"
                    response += f"   {article['url']}\n\n"
        else:
            for i, article in enumerate(articles, 1):
                response += f"{i}. **{article['title']}**\n"
                response += f"   {article['snippet']}\n"
                response += f"   {article['url']}\n\n"

        return response.strip()

    except Exception as e:
        return f"Wikipedia search failed: {str(e)}"


@register_function(
    name="get_news",
    description="Get current news headlines",
    category="information"
)
async def get_news(category: str = None, limit: int = 5) -> str:
    """Get current news headlines."""
    try:
        headlines = await news_service.get_top_headlines(category=category, limit=limit)

        if not headlines:
            return "No news headlines available at the moment"

        response = "Current news headlines:\n\n"

        for i, headline in enumerate(headlines, 1):
            response += f"{i}. **{headline['title']}**\n"
            if headline['description']:
                response += f"   {headline['description']}\n"
            response += f"   Source: {headline['source']}\n"
            if headline['url']:
                response += f"   URL: {headline['url']}\n"
            response += "\n"

        return response.strip()

    except Exception as e:
        return f"Failed to get news: {str(e)}"


@register_function(
    name="get_definition",
    description="Get definition of a word or term",
    category="information"
)
async def get_definition(word: str) -> str:
    """Get word definition using dictionary API."""
    try:
        url = f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}"

        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                if response.status == 200:
                    data = await response.json()

                    if data and len(data) > 0:
                        entry = data[0]
                        word_title = entry.get("word", word)

                        response_text = f"Definition of '{word_title}':\n\n"

                        for meaning in entry.get("meanings", []):
                            part_of_speech = meaning.get("partOfSpeech", "")
                            if part_of_speech:
                                response_text += f"**{part_of_speech.title()}:**\n"

                            for i, definition in enumerate(meaning.get("definitions", [])[:2], 1):
                                response_text += f"{i}. {definition.get('definition', '')}\n"

                                if definition.get("example"):
                                    response_text += f"   Example: {definition['example']}\n"

                            response_text += "\n"

                        return response_text.strip()
                else:
                    return await search_wikipedia(f"{word} definition", get_summary=True)

    except Exception as e:
        return await search_web(f"define {word}", num_results=2)


async def cleanup_web_services():
    """Clean up web service connections."""
    await web_search.close()
