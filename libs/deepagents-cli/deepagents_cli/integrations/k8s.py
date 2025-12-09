"""Kubernetes Agent Sandbox backend implementation."""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING

from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox

if TYPE_CHECKING:
    from agentic_sandbox import SandboxClient


class K8sBackend(BaseSandbox):
    """Kubernetes Agent Sandbox backend implementation conforming to SandboxBackendProtocol.

    This implementation uses the agentic-sandbox SDK to interact with sandboxes
    running in a Kubernetes cluster with the Agent Sandbox controller installed.

    The backend supports two connection modes:
    - Developer Mode (default): Uses kubectl port-forward for local development
    - Production Mode: Uses Gateway discovery when K8S_SANDBOX_GATEWAY is set
    """

    def __init__(self, sandbox: SandboxClient) -> None:
        """Initialize the K8sBackend with a SandboxClient.

        Args:
            sandbox: Kubernetes Agent Sandbox client instance
        """
        self._sandbox = sandbox
        self._timeout: int = 30 * 60  # 30 mins

    @property
    def id(self) -> str:
        """Unique identifier for the sandbox backend."""
        return self._sandbox.claim_name


    def execute(self, command: str) -> ExecuteResponse:
        """Execute a command in the sandbox and return ExecuteResponse.

        The K8s sandbox executes commands directly without a shell interpreter,
        so we wrap commands in `bash -c` to ensure proper shell interpretation
        of builtins, pipes, and other shell syntax.

        Args:
            command: Full shell command string to execute.

        Returns:
            ExecuteResponse with combined output, exit code, and truncation flag.

        Raises:
            RuntimeError: If the sandbox is not ready or communication fails.
        """
        # Wrap in bash -c to ensure shell interpretation (pipes, builtins, etc.)
        shell_command = f"bash -c {shlex.quote(command)}"
        result = self._sandbox.run(shell_command, timeout=self._timeout)

        # Combine stdout and stderr for unified output
        output = result.stdout + result.stderr

        return ExecuteResponse(
            output=output,
            exit_code=result.exit_code,
            truncated=False,
        )

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Download multiple files from the K8s sandbox.

        Uses the SDK's native read() method.
        Supports partial success - individual downloads may fail without
        affecting others.

        Args:
            paths: List of file paths to download.

        Returns:
            List of FileDownloadResponse objects, one per input path.
            Response order matches input order.
        """
        responses: list[FileDownloadResponse] = []

        for path in paths:
            try:
                # Use SDK's native read() - server handles absolute paths
                content = self._sandbox.read(path, timeout=self._timeout)
                responses.append(
                    FileDownloadResponse(
                        path=path,
                        content=content,
                        error=None,
                    )
                )
            except Exception:
                responses.append(
                    FileDownloadResponse(
                        path=path,
                        content=None,
                        error="file_not_found",
                    )
                )

        return responses

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Upload multiple files to the K8s sandbox.

        Uses the SDK's native write() method (patched to send full path).
        Supports partial success - individual uploads may fail without
        affecting others.

        Args:
            files: List of (path, content) tuples to upload.

        Returns:
            List of FileUploadResponse objects, one per input file.
            Response order matches input order.
        """
        responses: list[FileUploadResponse] = []

        for path, content in files:
            try:
                # Use SDK's native write() - now sends full path as query param
                self._sandbox.write(path, content, timeout=self._timeout)
                responses.append(FileUploadResponse(path=path, error=None))
            except Exception:
                responses.append(FileUploadResponse(path=path, error="permission_denied"))

        return responses
