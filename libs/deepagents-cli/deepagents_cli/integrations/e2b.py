"""E2B sandbox backend implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox

if TYPE_CHECKING:
    from e2b_code_interpreter import Sandbox


class E2BBackend(BaseSandbox):
    """E2B backend implementation conforming to SandboxBackendProtocol.

    This implementation inherits all file operation methods from BaseSandbox
    and only implements the execute() method using E2B's API.
    """

    def __init__(self, sandbox: Sandbox) -> None:
        """Initialize the E2BBackend with an E2B sandbox client.

        Args:
            sandbox: E2B sandbox instance
        """
        self._sandbox = sandbox
        self._timeout: int = 30 * 60  # 30 mins

    @property
    def id(self) -> str:
        """Unique identifier for the sandbox backend."""
        return self._sandbox.sandbox_id

    def execute(
        self,
        command: str,
    ) -> ExecuteResponse:
        """Execute a command in the sandbox and return ExecuteResponse.

        Args:
            command: Full shell command string to execute.

        Returns:
            ExecuteResponse with combined output, exit code, optional signal, and truncation flag.

        Raises:
            ConnectException: If the sandbox is unavailable (timed out, killed, etc.)
            SandboxException: If there's a sandbox-level error

        Note:
            E2B raises CommandExitException for non-zero exit codes, unlike other
            backends that just return the exit code. We catch this exception and
            convert it to a proper ExecuteResponse.

            Sandbox unavailability exceptions (ConnectException, SandboxException)
            are NOT caught - they propagate up to signal that the CLI should exit.
        """
        from e2b.sandbox.commands.command_handle import CommandExitException

        try:
            result = self._sandbox.commands.run(command, timeout=self._timeout)
            # Combine stdout and stderr for unified output
            output = result.stdout + result.stderr
            return ExecuteResponse(
                output=output,
                exit_code=result.exit_code,
                truncated=False,
            )
        except CommandExitException as e:
            # E2B raises this for non-zero exit codes - convert to ExecuteResponse
            output = e.stdout + e.stderr
            return ExecuteResponse(
                output=output,
                exit_code=e.exit_code,
                truncated=False,
            )
        # ConnectException/SandboxException are NOT caught - they propagate up
        # to signal sandbox unavailability (the CLI should exit)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Download multiple files from the E2B sandbox.

        E2B doesn't have a native batch download API, so files are downloaded
        individually. Supports partial success - individual downloads may fail
        without affecting others.

        Args:
            paths: List of file paths to download.

        Returns:
            List of FileDownloadResponse objects, one per input path.
            Response order matches input order.

        TODO: Map E2B API error strings to standardized FileOperationError codes.
        Currently only implements happy path.
        """
        responses: list[FileDownloadResponse] = []

        for path in paths:
            try:
                # E2B files.read() returns string content by default
                # Use format="bytes" to get bytes for binary files
                content = self._sandbox.files.read(path, format="bytes")
                responses.append(
                    FileDownloadResponse(
                        path=path,
                        content=content,
                        error=None,
                    )
                )
            except Exception:
                # TODO: Map specific E2B exceptions to FileOperationError codes
                responses.append(
                    FileDownloadResponse(
                        path=path,
                        content=None,
                        error="file_not_found",  # Default error for now
                    )
                )

        return responses

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Upload multiple files to the E2B sandbox.

        Uses E2B's write_files() batch API for efficiency.
        Supports partial success - individual uploads may fail without
        affecting others.

        Args:
            files: List of (path, content) tuples to upload.

        Returns:
            List of FileUploadResponse objects, one per input file.
            Response order matches input order.

        TODO: Map E2B API error strings to standardized FileOperationError codes.
        Currently only implements happy path.
        """
        # Convert to E2B's expected format for batch upload
        file_dicts = [{"path": path, "data": content} for path, content in files]

        try:
            self._sandbox.files.write_files(file_dicts)
            # On success, return success response for all files
            return [FileUploadResponse(path=path, error=None) for path, _ in files]
        except Exception:
            # If batch fails, try individual uploads for partial success
            responses: list[FileUploadResponse] = []
            for path, content in files:
                try:
                    self._sandbox.files.write(path, content)
                    responses.append(FileUploadResponse(path=path, error=None))
                except Exception:
                    # TODO: Map specific E2B exceptions to FileOperationError codes
                    responses.append(FileUploadResponse(path=path, error="permission_denied"))
            return responses
