from __future__ import annotations

import os
import unittest
import uuid

from agent_service.credential_store import (
    CredentialVault,
    InMemoryCredentialStore,
    UnavailableCredentialStore,
    WindowsCredentialStore,
)
from agent_service.errors import PersistenceError


class CredentialVaultTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryCredentialStore()
        self.vault = CredentialVault(self.store)

    def test_project_key_is_wrapped_by_separate_master_credential(self) -> None:
        project_id = str(uuid.uuid4())
        data_key = self.vault.create_project_key(project_id)
        master_key = self.store.get(CredentialVault.MASTER_TARGET)
        wrapped = self.store.get(self.vault._project_target(project_id))

        self.assertEqual(len(data_key), 32)
        self.assertIsNotNone(master_key)
        self.assertIsNotNone(wrapped)
        self.assertNotEqual(data_key, master_key)
        self.assertNotIn(data_key, wrapped or b"")
        self.assertEqual(self.vault.get_project_key(project_id), data_key)

    def test_missing_master_key_never_creates_silent_recovery_key(self) -> None:
        project_id = str(uuid.uuid4())
        self.vault.create_project_key(project_id)
        self.store.delete(CredentialVault.MASTER_TARGET)

        with self.assertRaises(PersistenceError) as raised:
            self.vault.get_project_key(project_id)

        self.assertEqual(raised.exception.code, "master_key_missing")
        self.assertIsNone(self.store.get(CredentialVault.MASTER_TARGET))

    def test_wrapped_key_tampering_fails_authentication(self) -> None:
        project_id = str(uuid.uuid4())
        self.vault.create_project_key(project_id)
        target = self.vault._project_target(project_id)
        wrapped = bytearray(self.store.get(target) or b"")
        wrapped[-3] = ord("A") if wrapped[-3] != ord("A") else ord("B")
        self.store.put(target, bytes(wrapped))

        with self.assertRaises(PersistenceError) as raised:
            self.vault.get_project_key(project_id)

        self.assertEqual(raised.exception.code, "project_key_authentication_failed")

    def test_provider_api_key_has_a_separate_credential_purpose(self) -> None:
        self.vault.put_provider_api_key("deepseek", "synthetic-test-api-key")

        self.assertTrue(self.vault.provider_api_key_configured("deepseek"))
        self.assertEqual(self.vault.get_provider_api_key("deepseek"), b"synthetic-test-api-key")
        self.assertIsNone(self.store.get(CredentialVault.MASTER_TARGET))
        self.assertTrue(self.vault.delete_provider_api_key("deepseek"))
        self.assertFalse(self.vault.provider_api_key_configured("deepseek"))

    def test_provider_workspace_id_has_a_separate_non_browser_purpose(self) -> None:
        self.vault.put_provider_workspace_id("alibaba-cloud-bailian", "llm-synthetic-workspace")

        self.assertTrue(self.vault.provider_workspace_id_configured("alibaba-cloud-bailian"))
        self.assertEqual(
            self.vault.get_provider_workspace_id("alibaba-cloud-bailian"),
            "llm-synthetic-workspace",
        )
        self.assertIsNone(self.store.get(CredentialVault.MASTER_TARGET))
        self.assertTrue(self.vault.delete_provider_workspace_id("alibaba-cloud-bailian"))
        self.assertFalse(self.vault.provider_workspace_id_configured("alibaba-cloud-bailian"))

    def test_unavailable_store_fails_closed(self) -> None:
        vault = CredentialVault(UnavailableCredentialStore())

        with self.assertRaises(PersistenceError) as raised:
            vault.create_project_key(str(uuid.uuid4()))

        self.assertEqual(raised.exception.code, "credential_store_unavailable")


@unittest.skipUnless(
    os.name == "nt" and os.environ.get("RUN_OS_CREDENTIAL_TESTS") == "1",
    "Windows Credential Manager smoke test is opt-in.",
)
class WindowsCredentialStoreSmokeTests(unittest.TestCase):
    def test_round_trip_uses_real_windows_credential_manager_and_cleans_up(self) -> None:
        store = WindowsCredentialStore()
        target = f"JDResumeAgent/test/{uuid.uuid4()}"
        secret = b"synthetic-credential-smoke-test"
        try:
            store.put(target, secret)
            self.assertEqual(store.get(target), secret)
        finally:
            store.delete(target)
        self.assertIsNone(store.get(target))


if __name__ == "__main__":
    unittest.main()
