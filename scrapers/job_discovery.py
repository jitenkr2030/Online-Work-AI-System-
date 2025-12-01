"""
Job Discovery Engine - Comprehensive web scraping system for finding online work opportunities
across multiple platforms with intelligent filtering and analysis
"""

import asyncio
import aiohttp
import json
import logging
import re
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import urllib.parse
from pathlib import Path
import time

# Import BeautifulSoup for HTML parsing
try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False
    logging.warning("BeautifulSoup not available, HTML parsing will be limited")

@dataclass
class ScrapingConfig:
    """Configuration for web scraping"""
    request_delay: float = 2.0
    max_retries: int = 3
    timeout: int = 30
    user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    proxy_enabled: bool = False
    cookies_enabled: bool = True
    javascript_enabled: bool = False

class JobDiscoveryEngine:
    """
    Advanced job discovery engine with multi-platform scraping capabilities
    """
    
    def __init__(self, config: Optional[ScrapingConfig] = None):
        self.logger = logging.getLogger(__name__)
        self.config = config or ScrapingConfig()
        
        # Initialize session
        self.session = None
        
        # Platform configurations
        self.platform_configs = {
            "upwork": {
                "base_url": "https://www.upwork.com",
                "search_paths": ["/nx/search/jobs/", "/ab/"],
                "selectors": {
                    "job_container": ".job-listing",
                    "title": ".job-title",
                    "description": ".job-description",
                    "budget": ".budget",
                    "skills": ".skill"
                },
                "rate_limit": 3.0
            },
            "fiverr": {
                "base_url": "https://www.fiverr.com",
                "search_paths": ["/gigs/", "/search/gigs/"],
                "selectors": {
                    "gig_container": ".gig-card",
                    "title": ".gig-title",
                    "description": ".gig-description",
                    "price": ".price",
                    "seller": ".seller-name"
                },
                "rate_limit": 2.0
            },
            "freelancer": {
                "base_url": "https://www.freelancer.com",
                "search_paths": ["/projects/", "/contest/"],
                "selectors": {
                    "project_container": ".project-listing",
                    "title": ".project-title",
                    "description": ".project-description",
                    "budget": ".budget",
                    "skills": ".skill-tag"
                },
                "rate_limit": 2.5
            },
            "mturk": {
                "base_url": "https://www.mturk.com",
                "search_paths": ["/mturk/searchbar", "/mturk/hits"],
                "selectors": {
                    "hit_container": ".hit-item",
                    "title": ".hit-title",
                    "description": ".hit-description",
                    "reward": ".reward"
                },
                "rate_limit": 1.0
            },
            "remoteok": {
                "base_url": "https://remoteok.io",
                "search_paths": ["/remote-dev-jobs"],
                "selectors": {
                    "job_container": ".job",
                    "title": ".position",
                    "company": ".company",
                    "location": ".location",
                    "tags": ".tags"
                },
                "rate_limit": 1.5
            }
        }
        
        # Job filtering criteria
        self.filter_criteria = {
            "min_budget": 5.0,  # Minimum $5
            "max_budget": 5000.0,  # Maximum $5000
            "min_hourly": 10.0,  # Minimum $10/hour
            "keywords": [
                "remote", "online", "freelance", "contract", "part-time", "work from home",
                "virtual", "independent", "consultant", "gig", "project"
            ],
            "exclude_keywords": [
                "onsite", "office", "in-person", "local", "full-time employee",
                "permanent", "full benefits", "stock options"
            ]
        }
        
        # Statistics tracking
        self.scraping_stats = {
            "total_requests": 0,
            "successful_requests": 0,
            "jobs_found": 0,
            "platform_breakdown": {},
            "average_time_per_platform": {}
        }
        
        # Create data directory
        self.data_dir = Path("data/jobs")
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    async def __aenter__(self):
        """Async context manager entry"""
        await self._create_session()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()
    
    async def _create_session(self):
        """Create aiohttp session with proper configuration"""
        connector = aiohttp.TCPConnector(
            limit=10,
            limit_per_host=5,
            ttl_dns_cache=300,
            use_dns_cache=True
        )
        
        timeout = aiohttp.ClientTimeout(total=self.config.timeout)
        
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers={"User-Agent": self.config.user_agent}
        )
    
    async def discover_tasks(self, platform: str) -> List[Any]:
        """
        Discover tasks from a specific platform
        """
        self.logger.info(f"Starting task discovery on {platform}")
        
        if platform not in self.platform_configs:
            self.logger.warning(f"Platform {platform} not configured")
            return []
        
        start_time = time.time()
        
        try:
            # Get platform configuration
            platform_config = self.platform_configs[platform]
            
            # Discover tasks based on platform type
            if platform in ["upwork", "freelancer"]:
                tasks = await self._discover_freelance_tasks(platform, platform_config)
            elif platform == "fiverr":
                tasks = await self._discover_fiverr_gigs(platform, platform_config)
            elif platform == "mturk":
                tasks = await self._discover_mturk_hits(platform, platform_config)
            elif platform == "remoteok":
                tasks = await self._discover_remote_jobs(platform, platform_config)
            else:
                tasks = await self._discover_generic_tasks(platform, platform_config)
            
            # Filter and process tasks
            filtered_tasks = await self._filter_and_process_tasks(tasks, platform)
            
            # Update statistics
            elapsed_time = time.time() - start_time
            await self._update_stats(platform, len(filtered_tasks), elapsed_time)
            
            self.logger.info(f"Found {len(filtered_tasks)} suitable tasks on {platform}")
            
            return filtered_tasks
            
        except Exception as e:
            self.logger.error(f"Error discovering tasks on {platform}: {str(e)}")
            return []
    
    async def _discover_freelance_tasks(self, platform: str, config: Dict) -> List[Dict]:
        """Discover tasks from freelance platforms (Upwork, Freelancer)"""
        tasks = []
        
        # Search terms to try
        search_terms = [
            "data entry", "content writing", "virtual assistant", "research",
            "transcription", "social media", "website development", "graphic design"
        ]
        
        for term in search_terms:
            try:
                # Build search URL
                search_url = await self._build_search_url(platform, term, config)
                
                # Scrape search results
                results = await self._scrape_search_results(search_url, config)
                tasks.extend(results)
                
                # Rate limiting
                await asyncio.sleep(config["rate_limit"])
                
            except Exception as e:
                self.logger.error(f"Error searching for '{term}' on {platform}: {str(e)}")
        
        return tasks
    
    async def _discover_fiverr_gigs(self, platform: str, config: Dict) -> List[Dict]:
        """Discover gigs from Fiverr"""
        # Fiverr categories to explore
        categories = [
            "data-entry", "content-writing", "digital-marketing", "voice-over",
            "translation", "research", "social-media", "programming"
        ]
        
        gigs = []
        
        for category in categories:
            try:
                category_url = f"{config['base_url']}/{category}"
                
                # Scrape category page
                category_results = await self._scrape_category_page(category_url, config)
                gigs.extend(category_results)
                
                await asyncio.sleep(config["rate_limit"])
                
            except Exception as e:
                self.logger.error(f"Error scraping {category} on Fiverr: {str(e)}")
        
        return gigs
    
    async def _discover_mturk_hits(self, platform: str, config: Dict) -> List[Dict]:
        """Discover HITs from Amazon Mechanical Turk"""
        # MTurk requires authentication, so we'll simulate with public HITs
        hits = []
        
        try:
            # Try to access publicly available HITs
            search_url = f"{config['base_url']}/mturk/browseaccept"
            
            response = await self._make_request(search_url)
            if response:
                # Parse HITs from response
                hits_data = await self._parse_mturk_hits(response, config)
                hits.extend(hits_data)
            
        except Exception as e:
            self.logger.error(f"Error discovering MTurk HITs: {str(e)}")
        
        return hits
    
    async def _discover_remote_jobs(self, platform: str, config: Dict) -> List[Dict]:
        """Discover remote jobs from RemoteOK"""
        jobs = []
        
        try:
            # Scrape main jobs page
            response = await self._make_request(config["base_url"] + config["search_paths"][0])
            
            if response:
                jobs_data = await self._parse_remote_jobs(response, config)
                jobs.extend(jobs_data)
            
        except Exception as e:
            self.logger.error(f"Error discovering remote jobs: {str(e)}")
        
        return jobs
    
    async def _discover_generic_tasks(self, platform: str, config: Dict) -> List[Dict]:
        """Discover tasks from generic platforms"""
        # Placeholder for other platforms
        return []
    
    async def _build_search_url(self, platform: str, term: str, config: Dict) -> str:
        """Build search URL for a platform"""
        base_url = config["base_url"]
        
        if platform == "upwork":
            # Upwork URL structure
            encoded_term = urllib.parse.quote(term)
            return f"{base_url}/nx/search/jobs/?q={encoded_term}&sort=recency"
        
        elif platform == "freelancer":
            # Freelancer URL structure
            encoded_term = urllib.parse.quote(term)
            return f"{base_url}/projects/search/{encoded_term}/"
        
        else:
            return f"{base_url}?q={urllib.parse.quote(term)}"
    
    async def _scrape_search_results(self, url: str, config: Dict) -> List[Dict]:
        """Scrape search results from a URL"""
        response = await self._make_request(url)
        
        if not response:
            return []
        
        if BS4_AVAILABLE:
            soup = BeautifulSoup(response, 'html.parser')
            return self._parse_search_results(soup, config)
        else:
            # Fallback parsing without BeautifulSoup
            return await self._fallback_parse_results(response)
    
    async def _scrape_category_page(self, url: str, config: Dict) -> List[Dict]:
        """Scrape category page (for platforms like Fiverr)"""
        response = await self._make_request(url)
        
        if not response:
            return []
        
        if BS4_AVAILABLE:
            soup = BeautifulSoup(response, 'html.parser')
            return self._parse_category_results(soup, config)
        else:
            return await self._fallback_parse_results(response)
    
    async def _parse_search_results(self, soup: BeautifulSoup, config: Dict) -> List[Dict]:
        """Parse search results using BeautifulSoup"""
        results = []
        
        # Get job container selector
        container_selector = config["selectors"]["job_container"]
        containers = soup.select(container_selector)
        
        for container in containers:
            try:
                # Extract job information
                title_elem = container.select_one(config["selectors"]["title"])
                description_elem = container.select_one(config["selectors"]["description"])
                budget_elem = container.select_one(config["selectors"]["budget"])
                skills_elems = container.select(config["selectors"]["skills"])
                
                if title_elem:
                    job_data = {
                        "title": title_elem.get_text().strip(),
                        "description": description_elem.get_text().strip() if description_elem else "",
                        "budget": self._extract_budget(budget_elem.get_text() if budget_elem else ""),
                        "skills": [elem.get_text().strip() for elem in skills_elems],
                        "source": "search_results"
                    }
                    
                    results.append(job_data)
            
            except Exception as e:
                self.logger.error(f"Error parsing job container: {str(e)}")
        
        return results
    
    async def _parse_category_results(self, soup: BeautifulSoup, config: Dict) -> List[Dict]:
        """Parse category page results"""
        results = []
        
        # This would be implemented based on platform-specific HTML structure
        return results
    
    async def _parse_mturk_hits(self, response: str, config: Dict) -> List[Dict]:
        """Parse MTurk HITs"""
        # Placeholder for MTurk parsing
        return []
    
    async def _parse_remote_jobs(self, response: str, config: Dict) -> List[Dict]:
        """Parse remote job listings"""
        # Placeholder for remote jobs parsing
        return []
    
    async def _fallback_parse_results(self, response: str) -> List[Dict]:
        """Fallback parsing without BeautifulSoup"""
        # Simple regex-based parsing
        results = []
        
        # Try to extract job titles and descriptions using regex
        title_matches = re.findall(r'<title[^>]*>(.*?)</title>', response, re.IGNORECASE)
        description_matches = re.findall(r'<meta[^>]*description[^>]*content=["\'](.*?)["\']', response, re.IGNORECASE)
        
        if title_matches:
            results.append({
                "title": title_matches[0],
                "description": description_matches[0] if description_matches else "",
                "source": "fallback_parsing"
            })
        
        return results
    
    async def _make_request(self, url: str) -> Optional[str]:
        """Make HTTP request with error handling and retries"""
        if not self.session:
            await self._create_session()
        
        for attempt in range(self.config.max_retries):
            try:
                self.scraping_stats["total_requests"] += 1
                
                async with self.session.get(url) as response:
                    if response.status == 200:
                        content = await response.text()
                        self.scraping_stats["successful_requests"] += 1
                        return content
                    else:
                        self.logger.warning(f"HTTP {response.status} for URL: {url}")
                        
            except Exception as e:
                self.logger.error(f"Request attempt {attempt + 1} failed for {url}: {str(e)}")
                
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(self.config.request_delay * (attempt + 1))
        
        return None
    
    def _extract_budget(self, budget_text: str) -> float:
        """Extract numerical budget from text"""
        if not budget_text:
            return 0.0
        
        # Remove currency symbols and normalize
        cleaned_text = re.sub(r'[^\d.]', ' ', budget_text)
        
        # Extract numbers
        numbers = re.findall(r'\d+(?:\.\d{2})?', cleaned_text)
        
        if numbers:
            return float(numbers[0])
        
        return 0.0
    
    async def _filter_and_process_tasks(self, tasks: List[Dict], platform: str) -> List[Any]:
        """Filter and process discovered tasks"""
        processed_tasks = []
        
        for task_data in tasks:
            try:
                # Apply filters
                if not await self._passes_filters(task_data):
                    continue
                
                # Create WorkTask object
                work_task = await self._create_work_task(task_data, platform)
                processed_tasks.append(work_task)
                
            except Exception as e:
                self.logger.error(f"Error processing task: {str(e)}")
        
        return processed_tasks
    
    async def _passes_filters(self, task_data: Dict) -> bool:
        """Check if task passes all filters"""
        title = task_data.get("title", "").lower()
        description = task_data.get("description", "").lower()
        budget = task_data.get("budget", 0)
        
        # Check budget filters
        if budget < self.filter_criteria["min_budget"]:
            return False
        
        if budget > self.filter_criteria["max_budget"]:
            return False
        
        # Check include keywords
        if self.filter_criteria["keywords"]:
            has_include_keyword = any(keyword.lower() in title or keyword.lower() in description
                                    for keyword in self.filter_criteria["keywords"])
            if not has_include_keyword:
                return False
        
        # Check exclude keywords
        if self.filter_criteria["exclude_keywords"]:
            has_exclude_keyword = any(keyword.lower() in title or keyword.lower() in description
                                    for keyword in self.filter_criteria["exclude_keywords"])
            if has_exclude_keyword:
                return False
        
        return True
    
    async def _create_work_task(self, task_data: Dict, platform: str) -> Any:
        """Create WorkTask object from task data"""
        # Import here to avoid circular import
        from ..core.system_architecture import WorkTask
        
        # Generate unique task ID
        task_id = f"{platform}_{int(time.time())}_{hash(task_data.get('title', ''))}"
        
        # Estimate time based on task type and budget
        estimated_time = self._estimate_task_time(task_data)
        
        # Determine difficulty level
        difficulty_level = self._assess_difficulty(task_data)
        
        # Extract skills required
        skills_required = task_data.get("skills", [])
        
        # Determine task type
        task_type = self._classify_task_type(task_data.get("title", ""), task_data.get("description", ""))
        
        return WorkTask(
            task_id=task_id,
            platform=platform,
            title=task_data.get("title", "Untitled Task"),
            description=task_data.get("description", ""),
            requirements=[],  # Could be extracted from description
            compensation=task_data.get("budget", 0),
            estimated_time=estimated_time,
            difficulty_level=difficulty_level,
            skills_required=skills_required,
            deadline=None,  # Not available in most scraping scenarios
            task_type=task_type,
            priority_score=0.5,  # Will be calculated by task analyzer
            ai_suitable=True,  # Will be determined by task analyzer
            human_approval_needed=False,  # Will be determined by task analyzer
            raw_data=task_data
        )
    
    def _estimate_task_time(self, task_data: Dict) -> int:
        """Estimate task completion time in minutes"""
        title = task_data.get("title", "").lower()
        description = task_data.get("description", "").lower()
        budget = task_data.get("budget", 0)
        
        base_time = 60  # 1 hour base
        
        # Time estimates based on task type
        if any(word in title or word in description for word in ["article", "blog", "content"]):
            # Content writing: ~100-150 words per minute
            word_count_match = re.search(r'(\d+)\s*words?', description)
            if word_count_match:
                word_count = int(word_count_match.group(1))
                base_time = max(30, word_count // 150 * 60)  # At least 30 minutes
            else:
                base_time = 120  # 2 hours for typical article
        
        elif any(word in title or word in description for word in ["data entry", "spreadsheet", "excel"]):
            # Data entry: ~1000 records per hour
            records_match = re.search(r'(\d+)\s*(records?|entries?|rows?)', description)
            if records_match:
                records = int(records_match.group(1))
                base_time = max(15, (records // 1000) * 60)
            else:
                base_time = 90  # 1.5 hours
        
        elif any(word in title or word in description for word in ["transcription", "audio"]):
            # Transcription: ~4x audio duration
            duration_match = re.search(r'(\d+)\s*(minutes?|mins?)', description)
            if duration_match:
                duration = int(duration_match.group(1))
                base_time = duration * 4  # 4x transcription time
            else:
                base_time = 60  # 1 hour
        
        elif any(word in title or word in description for word in ["design", "graphic"]):
            base_time = 180  # 3 hours for design tasks
        
        # Adjust based on budget (higher budget often means more complex)
        if budget > 500:
            base_time *= 1.5
        elif budget > 100:
            base_time *= 1.2
        
        return int(base_time)
    
    def _assess_difficulty(self, task_data: Dict) -> int:
        """Assess task difficulty (1-5 scale)"""
        title = task_data.get("title", "").lower()
        description = task_data.get("description", "").lower()
        budget = task_data.get("budget", 0)
        
        difficulty = 1  # Default easy
        
        # Difficulty indicators
        if any(word in title or word in description for word in ["expert", "senior", "advanced", "phd"]):
            difficulty = 5
        elif any(word in title or word in description for word in ["intermediate", "moderate", "some experience"]):
            difficulty = 3
        elif any(word in title or word in description for word in ["beginner", "simple", "easy", "entry level"]):
            difficulty = 1
        
        # Budget-based difficulty
        if budget > 1000:
            difficulty = max(difficulty, 4)
        elif budget > 500:
            difficulty = max(difficulty, 3)
        elif budget < 20:
            difficulty = min(difficulty, 2)
        
        return difficulty
    
    def _classify_task_type(self, title: str, description: str) -> str:
        """Classify task type"""
        text = f"{title} {description}".lower()
        
        if any(word in text for word in ["write", "article", "blog", "content", "copy"]):
            return "content_writing"
        elif any(word in text for word in ["data", "entry", "spreadsheet", "excel"]):
            return "data_entry"
        elif any(word in text for word in ["research", "analysis", "investigation"]):
            return "research"
        elif any(word in text for word in ["design", "graphic", "visual", "logo"]):
            return "design"
        elif any(word in text for word in ["code", "development", "website", "app"]):
            return "development"
        elif any(word in text for word in ["transcribe", "transcription", "audio"]):
            return "transcription"
        elif any(word in text for word in ["translate", "language"]):
            return "translation"
        elif any(word in text for word in ["virtual assistant", "admin", "support"]):
            return "virtual_assistant"
        else:
            return "general"
    
    async def _update_stats(self, platform: str, tasks_found: int, elapsed_time: float):
        """Update scraping statistics"""
        if platform not in self.scraping_stats["platform_breakdown"]:
            self.scraping_stats["platform_breakdown"][platform] = 0
        
        self.scraping_stats["platform_breakdown"][platform] += tasks_found
        self.scraping_stats["jobs_found"] += tasks_found
        self.scraping_stats["average_time_per_platform"][platform] = elapsed_time
    
    async def get_comprehensive_job_list(self, platforms: List[str]) -> Dict[str, List[Any]]:
        """Get comprehensive job list from multiple platforms"""
        self.logger.info(f"Starting comprehensive job discovery across {len(platforms)} platforms")
        
        all_jobs = {}
        
        async with JobDiscoveryEngine(self.config) as discovery_engine:
            # Discover jobs from each platform
            for platform in platforms:
                try:
                    self.logger.info(f"Discovering jobs on {platform}")
                    tasks = await discovery_engine.discover_tasks(platform)
                    all_jobs[platform] = tasks
                    
                    # Rate limiting between platforms
                    await asyncio.sleep(2.0)
                    
                except Exception as e:
                    self.logger.error(f"Error discovering jobs on {platform}: {str(e)}")
                    all_jobs[platform] = []
        
        # Save results to file
        await self._save_discovery_results(all_jobs)
        
        # Generate summary
        total_jobs = sum(len(jobs) for jobs in all_jobs.values())
        self.logger.info(f"Comprehensive discovery completed. Total jobs found: {total_jobs}")
        
        return all_jobs
    
    async def _save_discovery_results(self, results: Dict[str, List[Any]]):
        """Save discovery results to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.data_dir / f"discovery_{timestamp}.json"
        
        # Convert WorkTask objects to dictionaries for JSON serialization
        serializable_results = {}
        for platform, tasks in results.items():
            serializable_results[platform] = [
                {
                    "task_id": task.task_id,
                    "platform": task.platform,
                    "title": task.title,
                    "description": task.description,
                    "compensation": task.compensation,
                    "estimated_time": task.estimated_time,
                    "difficulty_level": task.difficulty_level,
                    "task_type": task.task_type,
                    "skills_required": task.skills_required
                }
                for task in tasks
            ]
        
        with open(filename, 'w') as f:
            json.dump(serializable_results, f, indent=2, default=str)
        
        self.logger.info(f"Discovery results saved to {filename}")
    
    def get_discovery_stats(self) -> Dict[str, Any]:
        """Get discovery statistics"""
        return {
            "total_requests": self.scraping_stats["total_requests"],
            "successful_requests": self.scraping_stats["successful_requests"],
            "success_rate": (
                self.scraping_stats["successful_requests"] / 
                max(1, self.scraping_stats["total_requests"])
            ),
            "total_jobs_found": self.scraping_stats["jobs_found"],
            "platform_breakdown": self.scraping_stats["platform_breakdown"],
            "average_times": self.scraping_stats["average_time_per_platform"],
            "configured_platforms": list(self.platform_configs.keys())
        }

# Example usage
async def main():
    """Example of using the JobDiscoveryEngine"""
    config = ScrapingConfig(request_delay=2.0, max_retries=3)
    
    async with JobDiscoveryEngine(config) as discovery:
        # Discover jobs from specific platforms
        platforms = ["upwork", "fiverr", "freelancer"]
        results = await discovery.get_comprehensive_job_list(platforms)
        
        # Print summary
        total_jobs = sum(len(jobs) for jobs in results.values())
        print(f"Total jobs discovered: {total_jobs}")
        
        # Print stats
        stats = discovery.get_discovery_stats()
        print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    asyncio.run(main())