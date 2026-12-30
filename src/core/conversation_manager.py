"""
Conversation Manager Module

This module handles conversation history, context management, and user session tracking.
It provides features for:
- Maintaining conversation history per user role
- Context-aware conversation flow
- Session management and timeout handling
- Conversation export and analysis
"""

import logging
from typing import Dict, List
from datetime import datetime
from collections import defaultdict

logger = logging.getLogger(__name__)


class ConversationManager:
    """
    Manages conversation history and context for different user roles.
    """

    def __init__(self, config: Dict):
        """
        Initialize the conversation manager.
        
        Args:
            config: System configuration dictionary
        """
        self.config = config
        self.max_history = config["system"]["max_conversation_history"]
        self.conversation_timeout = config["system"]["conversation_timeout"]
        
        # Storage for conversation histories by role
        self.conversations = defaultdict(list)
        self.session_metadata = defaultdict(dict)
        
        logger.info("Conversation manager initialized")

    def add_interaction(self, role: str, query: str, response: str, sources: List[Dict] = None):
        """
        Add a new interaction to the conversation history.
        
        Args:
            role: User role
            query: User query
            response: System response
            sources: Source documents used (optional)
        """
        try:
            interaction = {
                "timestamp": datetime.now().isoformat(),
                "query": query,
                "response": response,
                "sources": sources or [],
                "metadata": {
                    "query_length": len(query),
                    "response_length": len(response),
                    "source_count": len(sources) if sources else 0
                }
            }
            
            # Add to conversation history
            self.conversations[role].append(interaction)
            
            # Maintain maximum history length
            if len(self.conversations[role]) > self.max_history:
                self.conversations[role] = self.conversations[role][-self.max_history:]
            
            # Update session metadata
            self._update_session_metadata(role)
            
            logger.debug(f"Added interaction for role {role}")
            
        except Exception as e:
            logger.error(f"Error adding interaction: {e}")

    def get_context(self, role: str, context_length: int = 3) -> List[Dict]:
        """
        Get recent conversation context for a role.
        
        Args:
            role: User role
            context_length: Number of recent interactions to include
            
        Returns:
            List of recent interactions
        """
        try:
            # Check for session timeout
            if self._is_session_expired(role):
                logger.info(f"Session expired for role {role}, clearing history")
                self.clear_history(role)
                return []
            
            # Return recent interactions
            recent_interactions = self.conversations[role][-context_length:]
            
            logger.debug(f"Retrieved {len(recent_interactions)} context items for role {role}")
            return recent_interactions
            
        except Exception as e:
            logger.error(f"Error getting context: {e}")
            return []

    def get_full_history(self, role: str) -> List[Dict]:
        """
        Get the complete conversation history for a role.
        
        Args:
            role: User role
            
        Returns:
            Complete conversation history
        """
        try:
            if self._is_session_expired(role):
                logger.info(f"Session expired for role {role}")
                self.clear_history(role)
                return []
            
            return self.conversations[role].copy()
            
        except Exception as e:
            logger.error(f"Error getting full history: {e}")
            return []

    def clear_history(self, role: str):
        """
        Clear conversation history for a specific role.
        
        Args:
            role: User role to clear history for
        """
        try:
            self.conversations[role] = []
            self.session_metadata[role] = {
                "session_start": datetime.now().isoformat(),
                "last_activity": datetime.now().isoformat(),
                "interaction_count": 0
            }
            
            logger.info(f"Cleared conversation history for role {role}")
            
        except Exception as e:
            logger.error(f"Error clearing history: {e}")

    def get_history_length(self, role: str) -> int:
        """
        Get the length of conversation history for a role.
        
        Args:
            role: User role
            
        Returns:
            Number of interactions in history
        """
        return len(self.conversations.get(role, []))

    def _update_session_metadata(self, role: str):
        """Update session metadata for a role."""
        try:
            if role not in self.session_metadata:
                self.session_metadata[role] = {
                    "session_start": datetime.now().isoformat(),
                    "interaction_count": 0
                }
            
            self.session_metadata[role]["last_activity"] = datetime.now().isoformat()
            self.session_metadata[role]["interaction_count"] += 1
            
        except Exception as e:
            logger.error(f"Error updating session metadata: {e}")

    def _is_session_expired(self, role: str) -> bool:
        """Check if a session has expired."""
        try:
            if role not in self.session_metadata:
                return False
            
            last_activity_str = self.session_metadata[role].get("last_activity")
            if not last_activity_str:
                return False
            
            last_activity = datetime.fromisoformat(last_activity_str)
            time_since_activity = datetime.now() - last_activity
            
            return time_since_activity.total_seconds() > self.conversation_timeout
            
        except Exception as e:
            logger.error(f"Error checking session expiry: {e}")
            return False
