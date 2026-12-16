import asyncio
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Set

from communication.message import Message
from models.deliberation_models import (
    DeliberationMessage, DeliberationMessageOrigin, DeliberationMessageType,
)
from models.schemas import MessageType
from utils.helpers import generate_id
from utils.logger import get_logger

logger = get_logger("message_bus")


class MessageBus:
    """Asynchronous message broker for inter-agent communication and challenge exchange."""

    def __init__(
        self,
        max_messages_per_execution: int = 200,
        max_messages_per_agent: int = 50,
        max_response_depth: int = 3,
        event_callback: Optional[Callable[[dict], None]] = None,
    ):
        if min(max_messages_per_execution, max_messages_per_agent) < 1:
            raise ValueError("Message limits must be positive.")
        if max_response_depth < 0:
            raise ValueError("max_response_depth cannot be negative.")
        # Per-agent async inboxes
        self._inboxes: Dict[str, asyncio.Queue[Message]] = {}
        self._agent_executions: Dict[str, str] = {}
        self._agent_subtasks: Dict[str, str] = {}
        # Global audit log of all exchanged messages
        self._history: List[Message] = []
        self._message_ids: Set[str] = set()
        self._execution_counts: Dict[str, int] = defaultdict(int)
        self._agent_counts: Dict[str, int] = defaultdict(int)
        self.max_messages_per_execution = max_messages_per_execution
        self.max_messages_per_agent = max_messages_per_agent
        self.max_response_depth = max_response_depth
        self.event_callback = event_callback
        self._lock = asyncio.Lock()
        self._deliberation_roles: Dict[tuple[str, str], tuple[str, str]] = {}
        self._deliberation_capabilities: Dict[tuple[str, str], object] = {}

    def authorize_deliberation(
        self, execution_id: str, deliberation_id: str, claim_owner: str, peer: str,
    ) -> object:
        """Bind a discussion to its selected claim owner and independent peer."""
        if not execution_id or not deliberation_id or claim_owner == peer:
            raise ValueError("A discussion requires distinct authorized participants.")
        if any(self._agent_executions.get(agent_id) != execution_id for agent_id in (claim_owner, peer)):
            raise ValueError("Discussion participants must be registered for the execution.")
        key = (execution_id, deliberation_id)
        roles = (claim_owner, peer)
        if key in self._deliberation_roles:
            raise ValueError("Discussion participants cannot be reassigned.")
        self._deliberation_roles[key] = roles
        capability = object()
        self._deliberation_capabilities[key] = capability
        return capability

    def register_agent(
        self,
        agent_id: str,
        execution_id: str = "",
        subtask_id: str = "",
    ) -> None:
        """Register an agent and create its private async message inbox."""
        if not agent_id:
            raise ValueError("agent_id cannot be empty.")
        if agent_id not in self._inboxes:
            self._inboxes[agent_id] = asyncio.Queue()
            logger.debug(f"Registered agent [{agent_id}] with message bus.")
            for message in self._history:
                if message.effective_recipient_id != "ALL":
                    continue
                if execution_id and message.effective_execution_id != execution_id:
                    continue
                target_subtasks = message.metadata.get("target_subtask_ids")
                if target_subtasks and subtask_id not in target_subtasks:
                    continue
                if message.effective_sender_id != agent_id:
                    self._inboxes[agent_id].put_nowait(message)
        if execution_id:
            self._agent_executions[agent_id] = execution_id
        if subtask_id:
            self._agent_subtasks[agent_id] = subtask_id

    def unregister_agent(self, agent_id: str) -> None:
        """Remove agent inbox from message bus."""
        self._inboxes.pop(agent_id, None)
        self._agent_executions.pop(agent_id, None)
        self._agent_subtasks.pop(agent_id, None)

    def _validate_message(self, message: Message) -> None:
        if message.sender_agent_id and message.sender_id != message.sender_agent_id:
            raise ValueError("sender_id and sender_agent_id must identify the same agent.")
        if message.recipient_agent_id and message.recipient_id != message.recipient_agent_id:
            raise ValueError("recipient_id and recipient_agent_id must identify the same agent.")
        sender_id = message.effective_sender_id
        recipient_id = message.effective_recipient_id
        if sender_id not in self._inboxes:
            raise ValueError(f"Sender agent [{sender_id}] is not registered.")
        if recipient_id != "ALL" and recipient_id not in self._inboxes:
            raise ValueError(f"Recipient agent [{recipient_id}] is not registered.")
        execution_id = message.effective_execution_id
        if message.metadata.get("deliberation_exchange"):
            raw_protocol = message.metadata.get("deliberation_protocol")
            if not isinstance(raw_protocol, dict):
                raise ValueError("Deliberation messages require a structured protocol record.")
            protocol = DeliberationMessage.model_validate(raw_protocol)
            if protocol.message_type == DeliberationMessageType.CLAIM_PRESENTATION:
                allowed_types = {MessageType.CLAIM_PRESENTATION}
                expected_origin = DeliberationMessageOrigin.SPECIALIST_OUTPUT
            elif protocol.message_type == DeliberationMessageType.CHALLENGE:
                allowed_types = {MessageType.CHALLENGE}
                expected_origin = DeliberationMessageOrigin.PROVIDER_RESPONSE
            elif protocol.message_type == DeliberationMessageType.CLARIFICATION and protocol.response_outcome is None:
                allowed_types = {MessageType.CLARIFICATION}
                expected_origin = DeliberationMessageOrigin.DETERMINISTIC_COORDINATOR
            else:
                allowed_types = {
                    MessageType.RESPONSE, MessageType.CLARIFICATION, MessageType.EVIDENCE_RESPONSE,
                    MessageType.AGREEMENT, MessageType.DISAGREEMENT, MessageType.HANDOFF,
                }
                expected_origin = DeliberationMessageOrigin.PROVIDER_RESPONSE
            if message.message_type not in allowed_types or protocol.origin != expected_origin:
                raise ValueError("Deliberation envelope type or message origin is inconsistent.")
            if protocol.message_type in {
                DeliberationMessageType.CLAIM_PRESENTATION, DeliberationMessageType.CHALLENGE,
                DeliberationMessageType.CLARIFICATION,
            } or protocol.response_outcome is not None:
                roles = self._deliberation_roles.get((execution_id, protocol.deliberation_id))
                if roles is None:
                    raise ValueError("Deliberation participants were not authorized.")
                owner, peer = roles
                expected = (
                    (peer, owner) if protocol.message_type == DeliberationMessageType.CHALLENGE
                    or (protocol.message_type == DeliberationMessageType.CLARIFICATION
                        and protocol.response_outcome is None)
                    else (owner, peer)
                )
                if (sender_id, recipient_id) != expected:
                    raise ValueError("Deliberation sender or recipient is not authorized for this role.")
            if (
                protocol.message_id != message.message_id
                or protocol.execution_id != execution_id
                or protocol.sender_agent_id != sender_id
                or protocol.recipient_agent_id != recipient_id
                or protocol.content != message.content
                or protocol.response_to_message_id != message.reply_to_message_id
                or protocol.related_claim_ids != message.claim_references
                or protocol.related_evidence_ids != message.evidence_references
                or protocol.round_number != message.metadata.get("round_number")
            ):
                raise ValueError("Deliberation message does not match its protocol record.")
            prior = [
                item for item in self._history
                if item.effective_execution_id == execution_id
                and isinstance(item.metadata.get("deliberation_protocol"), dict)
            ]
            if protocol.sequence != len(prior) + 1:
                raise ValueError("Deliberation message sequence is out of order.")
            if protocol.message_type == DeliberationMessageType.CHALLENGE:
                presentation = next((
                    item for item in reversed(prior)
                    if item.metadata["deliberation_protocol"].get("deliberation_id") == protocol.deliberation_id
                    and item.metadata["deliberation_protocol"].get("message_type")
                    == DeliberationMessageType.CLAIM_PRESENTATION.value
                    and protocol.related_claim_ids[0] in item.claim_references
                    and item.effective_sender_id == recipient_id
                    and item.effective_recipient_id == sender_id
                ), None)
                if presentation is None:
                    raise ValueError("A challenge must follow the claim owner's presentation.")
            if protocol.response_outcome is not None:
                parent = next((item for item in prior if item.message_id == message.reply_to_message_id), None)
                parent_record = parent.metadata.get("deliberation_protocol") if parent else None
                if (
                    parent is None
                    or not isinstance(parent_record, dict)
                    or parent_record.get("deliberation_id") != protocol.deliberation_id
                    or parent_record.get("message_type") not in {
                        DeliberationMessageType.CHALLENGE.value,
                        DeliberationMessageType.CLARIFICATION.value,
                    }
                    or parent.effective_sender_id != recipient_id
                    or parent.effective_recipient_id != sender_id
                ):
                    raise ValueError("Deliberation response does not address an outstanding challenge.")
                if any(
                    item.reply_to_message_id == parent.message_id
                    and item.metadata["deliberation_protocol"].get("response_outcome") is not None
                    for item in prior
                ):
                    raise ValueError("The deliberation challenge was already answered.")
        if execution_id and self._agent_executions.get(sender_id, execution_id) != execution_id:
            raise ValueError(f"Sender agent [{sender_id}] is not registered for execution [{execution_id}].")
        if recipient_id != "ALL" and execution_id:
            recipient_execution = self._agent_executions.get(recipient_id, execution_id)
            if recipient_execution != execution_id:
                raise ValueError(f"Recipient agent [{recipient_id}] belongs to another execution.")
        if message.reply_to_message_id:
            parent = next(
                (item for item in reversed(self._history) if item.message_id == message.reply_to_message_id),
                None,
            )
            if parent is None:
                raise ValueError(f"Reply target [{message.reply_to_message_id}] was not found.")
            depth = int(parent.metadata.get("response_depth", 0)) + 1
            if depth > self.max_response_depth:
                raise RuntimeError("Maximum inter-agent response depth reached.")
            message.metadata["response_depth"] = depth

    async def publish(self, message: Message, *, deliberation_capability: Optional[object] = None) -> bool:
        """Publish a message to a specific agent inbox or broadcast to all registered agents."""
        async with self._lock:
            if message.message_id in self._message_ids:
                logger.debug("Ignoring duplicate message [%s].", message.message_id)
                return False
            if "deliberation_protocol" in message.metadata:
                if not message.metadata.get("deliberation_exchange"):
                    raise ValueError("Structured deliberation records require the deliberation envelope.")
                protocol = message.metadata["deliberation_protocol"]
                if not isinstance(protocol, dict):
                    raise ValueError("Deliberation messages require a structured protocol record.")
                key = (message.effective_execution_id, protocol.get("deliberation_id"))
                expected_capability = self._deliberation_capabilities.get(key)
                if expected_capability is None or deliberation_capability is not expected_capability:
                    raise ValueError("Deliberation publishing capability is not authorized.")
            self._validate_message(message)
            execution_id = message.effective_execution_id
            if execution_id and self._execution_counts[execution_id] >= self.max_messages_per_execution:
                raise RuntimeError(f"Message limit reached for execution [{execution_id}].")
            sender_id = message.effective_sender_id
            if self._agent_counts[sender_id] >= self.max_messages_per_agent:
                raise RuntimeError(f"Message limit reached for agent [{sender_id}].")

            self._message_ids.add(message.message_id)
            self._history.append(message)
            self._execution_counts[execution_id] += 1
            self._agent_counts[sender_id] += 1

            recipient_id = message.effective_recipient_id
            if recipient_id == "ALL":
                # Broadcast to every agent except the sender
                for agent_id, queue in self._inboxes.items():
                    target_subtasks = message.metadata.get("target_subtask_ids")
                    if agent_id != sender_id and (
                        not execution_id or self._agent_executions.get(agent_id, execution_id) == execution_id
                    ) and (not target_subtasks or self._agent_subtasks.get(agent_id) in target_subtasks):
                        await queue.put(message)
            else:
                # Direct message to specific agent inbox
                await self._inboxes[recipient_id].put(message)

        logger.debug(
            f"Message [{message.message_type}] from [{message.sender_id}] "
            f"-> [{message.recipient_id}]: {message.content[:50]}..."
        )
        if self.event_callback is not None:
            try:
                self.event_callback({
                    "event_type": "message_sent",
                    "timestamp": message.timestamp,
                    "message": message.model_dump(mode="json"),
                })
            except Exception:
                logger.warning("Message event callback failed.")
        return True

    async def get_message(self, agent_id: str, timeout: Optional[float] = 0.1) -> Optional[Message]:
        """Fetch the next available message for an agent with optional timeout."""
        if agent_id not in self._inboxes:
            return None
        queue = self._inboxes[agent_id]
        try:
            if timeout is not None:
                return await asyncio.wait_for(queue.get(), timeout=timeout)
            return await queue.get()
        except (asyncio.TimeoutError, TimeoutError):
            return None

    async def drain_inbox(self, agent_id: str) -> List[Message]:
        """Retrieve and drain all pending messages for an agent."""
        if agent_id not in self._inboxes:
            return []
        queue = self._inboxes[agent_id]
        messages = []
        while not queue.empty():
            try:
                messages.append(queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return messages

    def get_history(
        self,
        task_id: Optional[str] = None,
        message_type: Optional[MessageType] = None,
    ) -> List[Message]:
        """Retrieve filtered message history from the audit log."""
        results = self._history
        if task_id:
            results = [m for m in results if m.effective_execution_id == task_id]
        if message_type:
            results = [m for m in results if m.message_type == message_type]
        return list(results)

    async def challenge_finding(
        self,
        sender_id: str,
        target_agent_id: str,
        finding_or_claim: str,
        critique: str,
        task_id: str = "",
    ) -> Message:
        """Convenience method for one agent to formally challenge another agent's assertion."""
        msg = Message(
            sender_id=sender_id,
            recipient_id=target_agent_id,
            task_id=task_id,
            execution_id=task_id,
            message_type=MessageType.CHALLENGE,
            content=f"CHALLENGE: Assertion '{finding_or_claim}' disputed. Reason: {critique}",
            metadata={"target_assertion": finding_or_claim, "critique": critique},
        )
        await self.publish(msg)
        return msg

    async def share_evidence(
        self,
        sender_id: str,
        content: str,
        evidence_references: List[str],
        recipient_id: str = "ALL",
        task_id: str = "",
    ) -> Message:
        """Convenience method to publish evidence to collaborators."""
        msg = Message(
            sender_id=sender_id,
            recipient_id=recipient_id,
            task_id=task_id,
            execution_id=task_id,
            message_type=MessageType.EVIDENCE,
            content=content,
            evidence_references=evidence_references,
        )
        await self.publish(msg)
        return msg

    async def request_evidence(
        self,
        sender_id: str,
        recipient_id: str,
        content: str,
        claim_references: Optional[List[str]] = None,
        task_id: str = "",
        correlation_id: Optional[str] = None,
    ) -> Message:
        msg = Message(
            sender_id=sender_id,
            recipient_id=recipient_id,
            task_id=task_id,
            execution_id=task_id,
            message_type=MessageType.EVIDENCE_REQUEST,
            content=content,
            claim_references=claim_references or [],
            correlation_id=correlation_id or generate_id("corr"),
        )
        await self.publish(msg)
        return msg

    def clear(self) -> None:
        """Reset the message bus."""
        self._inboxes.clear()
        self._history.clear()
        self._deliberation_roles.clear()
        self._deliberation_capabilities.clear()

