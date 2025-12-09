"""Test sandbox integrations with upload/download functionality.

This module tests sandbox backends (RunLoop, Daytona, Modal, E2B) with support for
optional sandbox reuse to reduce test execution time.

Set REUSE_SANDBOX=1 environment variable to reuse sandboxes across tests within
a class. Otherwise, a fresh sandbox is created for each test method.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator

import pytest
from deepagents.backends.protocol import SandboxBackendProtocol
from deepagents.backends.sandbox import BaseSandbox

from deepagents_cli.integrations.sandbox_factory import create_sandbox


class BaseSandboxIntegrationTest(ABC):
    """Base class for sandbox integration tests.

    Subclasses must implement:
    - `sandbox` fixture: provides a sandbox instance for testing
    - `killed_sandbox` fixture: provides a killed sandbox for unavailability tests

    All test methods are defined here and will be inherited by concrete test classes.
    """

    @pytest.fixture(scope="class")
    @abstractmethod
    def sandbox(self) -> Iterator[SandboxBackendProtocol]:
        """Provide a sandbox instance for testing."""
        ...

    @pytest.fixture(scope="class")
    @abstractmethod
    def killed_sandbox(self) -> Iterator[SandboxBackendProtocol]:
        """Provide a killed sandbox for unavailability tests.

        Creates a fresh sandbox, verifies it works, shuts it down,
        and yields the dead backend.
        """
        ...

    def test_sandbox_creation(self, sandbox: SandboxBackendProtocol) -> None:
        """Test basic sandbox creation and command execution."""
        assert sandbox.id is not None
        result = sandbox.execute("echo 'hello'")
        assert result.output.strip() == "hello"

    def test_upload_single_file(self, sandbox: SandboxBackendProtocol) -> None:
        """Test uploading a single file."""
        test_path = "/tmp/test_upload_single.txt"
        test_content = b"Hello, Sandbox!"
        upload_responses = sandbox.upload_files([(test_path, test_content)])

        assert len(upload_responses) == 1
        assert upload_responses[0].path == test_path
        assert upload_responses[0].error is None

        # Verify file exists via command execution
        result = sandbox.execute(f"cat {test_path}")
        assert result.output.strip() == test_content.decode()

    def test_download_single_file(self, sandbox: SandboxBackendProtocol) -> None:
        """Test downloading a single file."""
        test_path = "/tmp/test_download_single.txt"
        test_content = b"Download test content"
        # Create file first
        sandbox.upload_files([(test_path, test_content)])

        # Download and verify
        download_responses = sandbox.download_files([test_path])

        assert len(download_responses) == 1
        assert download_responses[0].path == test_path
        assert download_responses[0].content == test_content
        assert download_responses[0].error is None

    def test_upload_download_roundtrip(self, sandbox: SandboxBackendProtocol) -> None:
        """Test upload followed by download for data integrity."""
        test_path = "/tmp/test_roundtrip.txt"
        test_content = b"Roundtrip test: special chars \n\t\r\x00"

        # Upload
        upload_responses = sandbox.upload_files([(test_path, test_content)])
        assert upload_responses[0].error is None

        # Download
        download_responses = sandbox.download_files([test_path])
        assert download_responses[0].error is None
        assert download_responses[0].content == test_content

    def test_upload_multiple_files(self, sandbox: SandboxBackendProtocol) -> None:
        """Test uploading multiple files in a single batch."""
        files = [
            ("/tmp/test_multi_1.txt", b"Content 1"),
            ("/tmp/test_multi_2.txt", b"Content 2"),
            ("/tmp/test_multi_3.txt", b"Content 3"),
        ]

        upload_responses = sandbox.upload_files(files)

        assert len(upload_responses) == 3
        for i, resp in enumerate(upload_responses):
            assert resp.path == files[i][0]
            assert resp.error is None

    def test_download_multiple_files(self, sandbox: SandboxBackendProtocol) -> None:
        """Test downloading multiple files in a single batch."""
        files = [
            ("/tmp/test_batch_1.txt", b"Batch 1"),
            ("/tmp/test_batch_2.txt", b"Batch 2"),
            ("/tmp/test_batch_3.txt", b"Batch 3"),
        ]

        # Upload files first
        sandbox.upload_files(files)

        # Download all at once
        paths = [f[0] for f in files]
        download_responses = sandbox.download_files(paths)

        assert len(download_responses) == 3
        for i, resp in enumerate(download_responses):
            assert resp.path == files[i][0]
            assert resp.content == files[i][1]
            assert resp.error is None

    @pytest.mark.skip(reason="Error handling not implemented yet.")
    def test_download_nonexistent_file(self, sandbox: SandboxBackendProtocol) -> None:
        """Test that downloading a non-existent file returns an error."""
        nonexistent_path = "/tmp/does_not_exist.txt"

        download_responses = sandbox.download_files([nonexistent_path])

        assert len(download_responses) == 1
        assert download_responses[0].path == nonexistent_path
        assert download_responses[0].content is None
        assert download_responses[0].error is not None

    def test_upload_binary_content(self, sandbox: SandboxBackendProtocol) -> None:
        """Test uploading binary content (not valid UTF-8)."""
        test_path = "/tmp/binary_file.bin"
        # Create binary content with all byte values
        test_content = bytes(range(256))

        upload_responses = sandbox.upload_files([(test_path, test_content)])

        assert len(upload_responses) == 1
        assert upload_responses[0].error is None

        # Verify by downloading
        download_responses = sandbox.download_files([test_path])
        assert download_responses[0].content == test_content

    def test_partial_success_upload(self, sandbox: SandboxBackendProtocol) -> None:
        """Test that batch upload supports partial success."""
        files = [
            ("/tmp/valid_upload.txt", b"Valid content"),
            ("/tmp/another_valid.txt", b"Another valid"),
        ]

        upload_responses = sandbox.upload_files(files)

        # Should get a response for each file
        assert len(upload_responses) == len(files)
        # At least verify we got responses with proper paths
        for i, resp in enumerate(upload_responses):
            assert resp.path == files[i][0]

    def test_execute_command_failure_returns_exit_code(
        self, sandbox: SandboxBackendProtocol
    ) -> None:
        """Test that a failing command returns ExecuteResponse with exit code, not exception."""
        result = sandbox.execute("exit 42")

        # Should return a proper response, not raise an exception
        assert result.exit_code == 42
        assert result.truncated is False

    def test_execute_sandbox_survives_command_failure(
        self, sandbox: SandboxBackendProtocol
    ) -> None:
        """Test that sandbox remains usable after a command failure."""
        # First command fails
        fail_result = sandbox.execute("exit 1")
        assert fail_result.exit_code == 1

        # Sandbox should still work
        success_result = sandbox.execute('echo "still working"')
        assert success_result.exit_code == 0
        assert "still working" in success_result.output

    def test_execute_command_not_found(
        self, sandbox: SandboxBackendProtocol
    ) -> None:
        """Test that command-not-found returns proper exit code and error message."""
        result = sandbox.execute("nonexistent_command_xyz_123")

        # Should return exit code 127 (command not found)
        assert result.exit_code == 127
        assert (
            "not found" in result.output.lower()
            or "command not found" in result.output.lower()
        )

    def test_execute_captures_stderr(
        self, sandbox: SandboxBackendProtocol
    ) -> None:
        """Test that stderr is captured in the output for failing commands."""
        result = sandbox.execute("ls /nonexistent_directory_xyz")

        # Should have non-zero exit code
        assert result.exit_code != 0
        # Error message should be captured
        assert (
            "no such file" in result.output.lower()
            or "cannot access" in result.output.lower()
        )

    def test_execute_multiple_consecutive_failures(
        self, sandbox: SandboxBackendProtocol
    ) -> None:
        """Test that multiple consecutive failures don't break the sandbox."""
        # Run several failing commands
        for exit_code in [1, 2, 42, 127]:
            result = sandbox.execute(f"exit {exit_code}")
            assert result.exit_code == exit_code

        # Sandbox should still work
        success_result = sandbox.execute("echo success")
        assert success_result.exit_code == 0
        assert "success" in success_result.output

    def test_execute_interleaved_success_and_failure(
        self, sandbox: SandboxBackendProtocol
    ) -> None:
        """Test interleaved successful and failing commands."""
        # Fail
        r1 = sandbox.execute("exit 1")
        assert r1.exit_code == 1

        # Succeed
        r2 = sandbox.execute("echo step1")
        assert r2.exit_code == 0
        assert "step1" in r2.output

        # Fail again
        r3 = sandbox.execute("false")  # false always returns 1
        assert r3.exit_code == 1

        # Succeed again
        r4 = sandbox.execute("echo step2")
        assert r4.exit_code == 0
        assert "step2" in r4.output

    def test_execute_with_environment_variables(
        self, sandbox: SandboxBackendProtocol
    ) -> None:
        """Test command execution with environment variables."""
        result = sandbox.execute("export MY_VAR=hello && echo $MY_VAR")

        assert result.exit_code == 0
        assert "hello" in result.output

    def test_execute_multiline_command(
        self, sandbox: SandboxBackendProtocol
    ) -> None:
        """Test executing multiple commands in sequence."""
        result = sandbox.execute("echo line1 && echo line2 && echo line3")

        assert result.exit_code == 0
        assert "line1" in result.output
        assert "line2" in result.output
        assert "line3" in result.output

    def test_execute_pipeline(
        self, sandbox: SandboxBackendProtocol
    ) -> None:
        """Test executing a pipeline of commands."""
        result = sandbox.execute("echo 'hello world' | tr 'a-z' 'A-Z'")

        assert result.exit_code == 0
        assert "HELLO WORLD" in result.output

    def test_execute_on_killed_sandbox_raises_exception(
        self, killed_sandbox: SandboxBackendProtocol
    ) -> None:
        """Test that executing a command on a killed sandbox raises an exception.

        This simulates what happens when a sandbox times out or is killed externally.
        The backend should raise an exception to signal that the CLI should exit.
        """
        # Try to execute a command on the killed sandbox - should raise
        with pytest.raises(Exception):
            killed_sandbox.execute("echo should fail")

    @pytest.mark.skip(reason="Error handling not implemented yet.")
    def test_partial_success_download(self, sandbox: SandboxBackendProtocol) -> None:
        """Test that batch download supports partial success."""
        # Create one valid file
        valid_path = "/tmp/valid_file.txt"
        valid_content = b"Valid"
        sandbox.upload_files([(valid_path, valid_content)])

        # Request both valid and invalid files
        paths = [valid_path, "/tmp/does_not_exist.txt"]
        download_responses = sandbox.download_files(paths)

        assert len(download_responses) == 2
        # First should succeed
        assert download_responses[0].path == valid_path
        assert download_responses[0].content == valid_content
        assert download_responses[0].error is None
        # Second should fail
        assert download_responses[1].path == "/tmp/does_not_exist.txt"
        assert download_responses[1].content is None
        assert download_responses[1].error is not None

    @pytest.mark.skip(
        reason="Error handling not yet implemented in sandbox providers - requires implementation"
    )
    def test_download_error_file_not_found(self, sandbox: SandboxBackendProtocol) -> None:
        """Test downloading a non-existent file returns file_not_found error.

        Expected behavior: download_files should return FileDownloadResponse with
        error='file_not_found' when the requested file doesn't exist.
        """
        responses = sandbox.download_files(["/tmp/nonexistent_test_file.txt"])

        assert len(responses) == 1
        assert responses[0].path == "/tmp/nonexistent_test_file.txt"
        assert responses[0].content is None
        assert responses[0].error == "file_not_found"

    @pytest.mark.skip(
        reason="Error handling not yet implemented in sandbox providers - requires implementation"
    )
    def test_download_error_is_directory(self, sandbox: SandboxBackendProtocol) -> None:
        """Test downloading a directory returns is_directory error.

        Expected behavior: download_files should return FileDownloadResponse with
        error='is_directory' when trying to download a directory as a file.
        """
        # Create a directory
        sandbox.execute("mkdir -p /tmp/test_directory")

        responses = sandbox.download_files(["/tmp/test_directory"])

        assert len(responses) == 1
        assert responses[0].path == "/tmp/test_directory"
        assert responses[0].content is None
        assert responses[0].error == "is_directory"

    @pytest.mark.skip(
        reason="Error handling not yet implemented in sandbox providers - requires implementation"
    )
    def test_upload_error_parent_not_found(self, sandbox: SandboxBackendProtocol) -> None:
        """Test uploading to a path with non-existent parent returns parent_not_found error.

        Expected behavior: upload_files should return FileUploadResponse with
        error='parent_not_found' when the parent directory doesn't exist and
        can't be created automatically.

        Note: This test may need adjustment based on whether sandbox providers
        auto-create parent directories or not.
        """
        # Try to upload to a path where the parent is a file, not a directory
        # First create a file
        sandbox.upload_files([("/tmp/parent_is_file.txt", b"I am a file")])

        # Now try to upload as if parent_is_file.txt were a directory
        responses = sandbox.upload_files([("/tmp/parent_is_file.txt/child.txt", b"child")])

        assert len(responses) == 1
        assert responses[0].path == "/tmp/parent_is_file.txt/child.txt"
        # Could be parent_not_found or invalid_path depending on implementation
        assert responses[0].error in ("parent_not_found", "invalid_path")

    @pytest.mark.skip(
        reason="Error handling not yet implemented in sandbox providers - requires implementation"
    )
    def test_upload_error_invalid_path(self, sandbox: SandboxBackendProtocol) -> None:
        """Test uploading with invalid path returns invalid_path error.

        Expected behavior: upload_files should return FileUploadResponse with
        error='invalid_path' for malformed paths (null bytes, invalid chars, etc).
        """
        # Test with null byte (invalid in most filesystems)
        responses = sandbox.upload_files([("/tmp/file\x00name.txt", b"content")])

        assert len(responses) == 1
        assert responses[0].path == "/tmp/file\x00name.txt"
        assert responses[0].error == "invalid_path"

    @pytest.mark.skip(
        reason="Error handling not yet implemented in sandbox providers - requires implementation"
    )
    def test_download_error_invalid_path(self, sandbox: SandboxBackendProtocol) -> None:
        """Test downloading with invalid path returns invalid_path error.

        Expected behavior: download_files should return FileDownloadResponse with
        error='invalid_path' for malformed paths (null bytes, invalid chars, etc).
        """
        # Test with null byte (invalid in most filesystems)
        responses = sandbox.download_files(["/tmp/file\x00name.txt"])

        assert len(responses) == 1
        assert responses[0].path == "/tmp/file\x00name.txt"
        assert responses[0].content is None
        assert responses[0].error == "invalid_path"

    @pytest.mark.skip(
        reason="Error handling not yet implemented in sandbox providers - requires implementation"
    )
    def test_upload_to_existing_directory_path(self, sandbox: SandboxBackendProtocol) -> None:
        """Test uploading to a path that is an existing directory.

        Expected behavior: This should either succeed by overwriting or return
        an appropriate error. The exact behavior depends on the sandbox provider.
        """
        # Create a directory
        sandbox.execute("mkdir -p /tmp/test_dir_upload")

        # Try to upload a file with the same name as the directory
        responses = sandbox.upload_files([("/tmp/test_dir_upload", b"file content")])

        assert len(responses) == 1
        assert responses[0].path == "/tmp/test_dir_upload"
        # Behavior depends on implementation - just verify we get a response


class TestRunLoopIntegration(BaseSandboxIntegrationTest):
    """Test RunLoop backend integration."""

    @pytest.fixture(scope="class")
    def sandbox(self) -> Iterator[BaseSandbox]:
        """Provide a RunLoop sandbox instance."""
        with create_sandbox("runloop") as sandbox:
            yield sandbox

    @pytest.fixture(scope="class")
    def killed_sandbox(self) -> Iterator[SandboxBackendProtocol]:
        """Provide a killed RunLoop sandbox for unavailability tests."""
        with create_sandbox("runloop") as backend:
            # Verify the sandbox works before killing
            result = backend.execute("echo hello")
            assert result.exit_code == 0, "Sandbox should work before being killed"

            # Shut down the sandbox
            backend._client.devboxes.shutdown(id=backend._devbox_id)  # type: ignore[attr-defined]

            yield backend


class TestDaytonaIntegration(BaseSandboxIntegrationTest):
    """Test Daytona backend integration."""

    @pytest.fixture(scope="class")
    def sandbox(self) -> Iterator[BaseSandbox]:
        """Provide a Daytona sandbox instance."""
        with create_sandbox("daytona") as sandbox:
            yield sandbox

    @pytest.fixture(scope="class")
    def killed_sandbox(self) -> Iterator[SandboxBackendProtocol]:
        """Provide a killed Daytona sandbox for unavailability tests."""
        with create_sandbox("daytona") as backend:
            # Verify the sandbox works before killing
            result = backend.execute("echo hello")
            assert result.exit_code == 0, "Sandbox should work before being killed"

            # Shut down the sandbox
            backend._sandbox.delete()  # type: ignore[attr-defined]

            yield backend


class TestModalIntegration(BaseSandboxIntegrationTest):
    """Test Modal backend integration."""

    @pytest.fixture(scope="class")
    def sandbox(self) -> Iterator[BaseSandbox]:
        """Provide a Modal sandbox instance."""
        with create_sandbox("modal") as sandbox:
            yield sandbox

    @pytest.fixture(scope="class")
    def killed_sandbox(self) -> Iterator[SandboxBackendProtocol]:
        """Provide a killed Modal sandbox for unavailability tests."""
        with create_sandbox("modal") as backend:
            # Verify the sandbox works before killing
            result = backend.execute("echo hello")
            assert result.exit_code == 0, "Sandbox should work before being killed"

            # Shut down the sandbox
            backend._sandbox.terminate()  # type: ignore[attr-defined]

            yield backend


class TestE2BIntegration(BaseSandboxIntegrationTest):
    """Test E2B backend integration."""

    @pytest.fixture(scope="class")
    def sandbox(self) -> Iterator[BaseSandbox]:
        """Provide an E2B sandbox instance."""
        with create_sandbox("e2b") as sandbox:
            yield sandbox

    @pytest.fixture(scope="class")
    def killed_sandbox(self) -> Iterator[SandboxBackendProtocol]:
        """Provide a killed E2B sandbox for unavailability tests."""
        with create_sandbox("e2b") as backend:
            # Verify the sandbox works before killing
            result = backend.execute("echo hello")
            assert result.exit_code == 0, "Sandbox should work before being killed"

            # Shut down the sandbox
            backend._sandbox.kill()  # type: ignore[attr-defined]

            yield backend


class TestK8sIntegration(BaseSandboxIntegrationTest):
    """Test Kubernetes Agent Sandbox backend integration.

    Prerequisites:
    - Running Kubernetes cluster with Agent Sandbox controller
    - kubectl configured and authenticated
    - SandboxTemplate 'python-sandbox-template' in 'default' namespace

    Environment Variables:
    - K8S_SANDBOX_TEMPLATE: SandboxTemplate name (default: python-sandbox-template)
    - K8S_SANDBOX_NAMESPACE: Kubernetes namespace (default: default)
    - K8S_SANDBOX_GATEWAY: Gateway name for production mode (optional)
    - K8S_SANDBOX_GATEWAY_NAMESPACE: Gateway namespace (default: default)
    """

    @pytest.fixture(scope="class")
    def sandbox(self) -> Iterator[BaseSandbox]:
        """Provide a K8s sandbox instance."""
        with create_sandbox("k8s") as sandbox:
            yield sandbox

    @pytest.fixture(scope="class")
    def killed_sandbox(self) -> Iterator[SandboxBackendProtocol]:
        """Provide a killed K8s sandbox for unavailability tests.

        Note: The K8s SDK manages sandbox lifecycle via context manager.
        We simulate a killed sandbox by terminating the port-forward process,
        which breaks the connection immediately.
        """
        with create_sandbox("k8s") as backend:
            # Verify the sandbox works before killing
            result = backend.execute("echo hello")
            assert result.exit_code == 0, "Sandbox should work before being killed"

            # Kill the port-forward process to break the connection
            if backend._sandbox.port_forward_process:  # type: ignore[attr-defined]
                backend._sandbox.port_forward_process.terminate()  # type: ignore[attr-defined]
                try:
                    backend._sandbox.port_forward_process.wait(timeout=2)  # type: ignore[attr-defined]
                except Exception:
                    backend._sandbox.port_forward_process.kill()  # type: ignore[attr-defined]

            yield backend
