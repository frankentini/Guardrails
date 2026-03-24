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

"""Tests for normalize_message_content utility."""

import pytest

from nemoguardrails.utils import normalize_message_content


class TestNormalizeMessageContent:
    """Tests for the normalize_message_content helper."""

    def test_plain_string_passthrough(self):
        """Plain string content is returned unchanged."""
        assert normalize_message_content("Hello world") == "Hello world"

    def test_empty_string(self):
        """Empty string is returned unchanged."""
        assert normalize_message_content("") == ""

    def test_none_returns_empty_string(self):
        """None content is normalized to empty string."""
        assert normalize_message_content(None) == ""

    def test_single_text_part(self):
        """Single-element multi-part content returns the text."""
        content = [{"type": "text", "text": "Hello"}]
        assert normalize_message_content(content) == "Hello"

    def test_multiple_text_parts(self):
        """Multiple text parts are joined with newlines."""
        content = [
            {"type": "text", "text": "First part"},
            {"type": "text", "text": "Second part"},
        ]
        assert normalize_message_content(content) == "First part\nSecond part"

    def test_mixed_content_types(self):
        """Non-text parts (e.g. image_url) are skipped, only text extracted."""
        content = [
            {"type": "text", "text": "Describe this image"},
            {"type": "image_url", "image_url": {"url": "https://example.com/img.png"}},
        ]
        assert normalize_message_content(content) == "Describe this image"

    def test_empty_list(self):
        """Empty list falls back to str() representation."""
        assert normalize_message_content([]) == "[]"

    def test_list_of_plain_strings(self):
        """List of plain strings (non-dict) are joined."""
        content = ["Hello", "World"]
        assert normalize_message_content(content) == "Hello\nWorld"

    def test_text_part_with_empty_text(self):
        """Text part with empty text field is included as empty string."""
        content = [{"type": "text", "text": ""}]
        assert normalize_message_content(content) == ""

    def test_numeric_content_converted(self):
        """Numeric content is converted to string."""
        assert normalize_message_content(42) == "42"

    def test_text_part_missing_text_key(self):
        """Text part missing 'text' key uses empty string."""
        content = [{"type": "text"}]
        assert normalize_message_content(content) == ""
