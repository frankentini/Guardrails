# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for UtteranceBotActionScriptUpdated event validation (issue #1696).

The validator should reject events that lack the required 'interim_script' field.
Previously, a trailing space in the type comparison string caused the validator
to never trigger, silently accepting invalid events.
"""

import pytest

from nemoguardrails.utils import ensure_valid_event, is_valid_event


def _make_event(event_type: str, **kwargs):
    """Create a minimal event dict for testing."""
    event = {"type": event_type, "uid": "test-uid", "source_uid": "test"}
    event.update(kwargs)
    return event


class TestUtteranceBotActionScriptUpdatedValidator:
    """Regression tests for issue #1696: trailing space in event type comparison."""

    def test_valid_event_with_interim_script(self):
        """A valid UtteranceBotActionScriptUpdated event should pass validation."""
        event = _make_event(
            "UtteranceBotActionScriptUpdated",
            interim_script="Hello, how can I help?",
            action_uid="a-uid",
        )
        assert is_valid_event(event) is True

    def test_invalid_event_missing_interim_script(self):
        """An event missing 'interim_script' should fail validation (issue #1696)."""
        event = _make_event(
            "UtteranceBotActionScriptUpdated",
            action_uid="a-uid",
        )
        assert is_valid_event(event) is False

    def test_ensure_valid_event_raises_on_missing_interim_script(self):
        """ensure_valid_event should raise AssertionError for missing interim_script."""
        event = _make_event(
            "UtteranceBotActionScriptUpdated",
            action_uid="a-uid",
        )
        with pytest.raises(AssertionError):
            ensure_valid_event(event)

    def test_invalid_event_wrong_type_interim_script(self):
        """An event with non-string 'interim_script' should fail validation."""
        event = _make_event(
            "UtteranceBotActionScriptUpdated",
            interim_script=123,
            action_uid="a-uid",
        )
        assert is_valid_event(event) is False

    def test_other_event_types_unaffected(self):
        """Validators for other event types should still work correctly."""
        # StartUtteranceBotAction without 'script' should fail
        event = _make_event("StartUtteranceBotAction", action_uid="a-uid")
        assert is_valid_event(event) is False

        # UtteranceBotActionFinished without 'final_script' should fail
        event = _make_event(
            "UtteranceBotActionFinished",
            is_success=True,
            action_uid="a-uid",
        )
        assert is_valid_event(event) is False
