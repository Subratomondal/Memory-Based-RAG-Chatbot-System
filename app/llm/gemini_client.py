"""
Google Gemini API Client
"""

import google.generativeai as genai
from typing import List, Dict, Any, Optional
from app.config import settings
from app.utils.logger import log_info, log_error

# Configure Gemini
genai.configure(api_key=settings.GOOGLE_API_KEY)


class GeminiClient:
    """Google Gemini API client"""
    
    def __init__(self, model_name: str = settings.GEMINI_MODEL):
        """Initialize Gemini client"""
        self.model_name = model_name
        self.model = genai.GenerativeModel(model_name)
        log_info(f"✅ Gemini client initialized with model: {model_name}")
    
    def generate_response(
        self,
        prompt: str,
        temperature: float = settings.DEFAULT_TEMPERATURE,
        max_tokens: int = settings.MAX_TOKENS
    ) -> str:
        """
        Generate response from Gemini with token logging
        """
        try:
            generation_config = genai.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            )
            
            # Count input tokens (approximate)
            input_tokens = len(prompt.split()) * 1.3  # Rough estimate
            
            response = self.model.generate_content(
                prompt,
                generation_config=generation_config
            )
            
            result = response.text
            
            # Count output tokens (approximate)
            output_tokens = len(result.split()) * 1.3  # Rough estimate
            
            # Get actual usage if available
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                actual_input = response.usage_metadata.prompt_token_count
                actual_output = response.usage_metadata.candidates_token_count
                log_info(f"🎯 Generated response | Input: {actual_input} tokens | Output: {actual_output} tokens | Total: {actual_input + actual_output} tokens")
            else:
                log_info(f"🎯 Generated response | Input: ~{int(input_tokens)} tokens | Output: ~{int(output_tokens)} tokens | Total: ~{int(input_tokens + output_tokens)} tokens")
            
            return result
        
        except Exception as e:
            log_error(f"Gemini API error: {str(e)}")
            raise Exception(f"Failed to generate response: {str(e)}")
    
    def generate_with_conversation(
        self,
        messages: List[Dict[str, str]],
        temperature: float = settings.DEFAULT_TEMPERATURE,
        max_tokens: int = settings.MAX_TOKENS
    ) -> str:
        """
        Generate response with conversation history
        
        Args:
            messages: List of conversation messages with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            
        Returns:
            Generated response
        """
        try:
            # Convert messages to Gemini chat format
            chat = self.model.start_chat(history=[])
            
            for msg in messages[:-1]:  # All except last (which is current question)
                if msg['role'] == 'user':
                    chat.send_message(msg['content'])
                # Assistant messages are automatically tracked
            
            # Send final user message and get response
            generation_config = genai.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            )
            
            final_message = messages[-1]['content']
            response = chat.send_message(
                final_message,
                generation_config=generation_config
            )
            
            return response.text
        
        except Exception as e:
            log_error(f"Gemini conversation API error: {str(e)}")
            # Fallback to simple prompt
            prompt = "\n".join([f"{m['role']}: {m['content']}" for m in messages])
            return self.generate_response(prompt, temperature, max_tokens)


# Global Gemini client instance
gemini_client = GeminiClient()
