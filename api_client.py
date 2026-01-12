"""
API Client for DeepSeek Chat Completions.

Handles all API interactions with configurable:
- Base URL (default: https://api.deepseek.com)
- Model (default: deepseek-chat)
- Temperature, max_tokens
- Retry logic and rate limiting
"""

import time
from typing import List, Dict, Optional, Tuple
from openai import OpenAI, APIError


class APIConfig:
    """Configuration for API client."""
    
    def __init__(
        self,
        base_url: str = "https://api.deepseek.com",
        api_key: str = "",
        model: str = "deepseek-chat",
        temperature: float = 1.0,
        max_tokens: int = 8192,
    ):
        """
        Initialize API configuration.
        
        Args:
            base_url: API base URL
            api_key: API key for authentication
            model: Model name (e.g., "deepseek-chat")
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum response tokens
        """
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def __repr__(self) -> str:
        return (
            f"APIConfig(model={self.model}, temp={self.temperature}, "
            f"max_tokens={self.max_tokens})"
        )


class APIClient:
    """Client for chat completion API calls."""
    
    def __init__(self, config: APIConfig):
        """
        Initialize API client.
        
        Args:
            config: APIConfig instance
        """
        self.config = config
        self.client = OpenAI(base_url=config.base_url, api_key=config.api_key)
        self.call_count = 0
        self.total_tokens = 0
    
    def chat_complete(
        self,
        messages: List[Dict],
        retry_count: int = 2,
        delay_sec: float = 1.0,
    ) -> str:
        """
        Make a chat completion API call.
        
        Args:
            messages: List of message dicts with "role" and "content"
            retry_count: Number of retries on failure
            delay_sec: Delay between retries
        
        Returns:
            Model response text
        
        Raises:
            APIError: If API call fails after retries
        """
        last_error = None
        
        for attempt in range(retry_count):
            try:
                response = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=messages,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                )
                
                # Record statistics
                self.call_count += 1
                if hasattr(response, "usage"):
                    self.total_tokens += response.usage.total_tokens
                
                return response.choices[0].message.content
            
            except APIError as e:
                last_error = e
                
                if attempt < retry_count - 1:
                    print(f"API error (attempt {attempt+1}): {e}")
                    print(f"Retrying in {delay_sec} seconds...")
                    time.sleep(delay_sec)
                else:
                    print(f"API error (final attempt): {e}")
        
        raise last_error or APIError("Unknown API error")
    
    def multi_turn_chat(
        self,
        messages: List[Dict],
        user_inputs: List[str],
        max_rounds: int = 3,
    ) -> Tuple[str, List[Dict]]:
        """
        Conduct multi-turn conversation.
        
        Args:
            messages: Initial system message
            user_inputs: List of user messages for each round
            max_rounds: Maximum number of rounds
        
        Returns:
            Tuple of (final_response, full_conversation_history)
        """
        history = messages.copy()
        
        for round_num in range(min(len(user_inputs), max_rounds)):
            # Add user message
            history.append({"role": "user", "content": user_inputs[round_num]})
            
            # Get response
            response = self.chat_complete(history)
            
            # Add assistant response to history
            history.append({"role": "assistant", "content": response})
        
        return response, history
    
    def get_stats(self) -> Dict:
        """Get usage statistics."""
        return {
            "calls": self.call_count,
            "total_tokens": self.total_tokens,
            "avg_tokens_per_call": (
                self.total_tokens / self.call_count if self.call_count > 0 else 0
            ),
        }
