"""Resolve が成功と返しても、設定や位置が違えば止まることを確かめる。"""

import unittest
from unittest import mock

from drs import inside_resolve


class Item:
    def __init__(self, start, frames, amount=None):
        self.start, self.frames, self.state, self.fixed = start, frames, {"isEnabled": False, "amount": 0}, amount

    def GetStart(self):
        return self.start

    def GetDuration(self):
        return self.frames

    def SetVoiceIsolationState(self, state):
        self.state = {**state, "amount": self.fixed or state["amount"]}
        return True

    def GetVoiceIsolationState(self):
        return self.state


class IsolateTest(unittest.TestCase):
    job = {"project": "drs-x", "sound": "/a.wav", "blank": "/b.mp4", "parts": [{"frames": 30, "amount": 50}, {"frames": 60, "amount": 100}]}

    def run_with(self, make):
        """並べたものを、make で変えて返す Resolve を使う。"""
        project, self.placed = mock.MagicMock(), []

        def append(rows):
            row = rows[0]
            item = make(row["recordFrame"], row["endFrame"] - row["startFrame"])
            self.placed.append((row, item))
            return [item]

        pool = project.GetMediaPool.return_value
        pool.AppendToTimeline.side_effect = append
        pool.CreateEmptyTimeline.return_value.GetStartFrame.return_value = 1000
        pool.CreateEmptyTimeline.return_value.GetEndFrame.return_value = 1090
        pool.GetRootFolder.return_value.GetClipList.return_value = [mock.Mock(GetClipProperty=lambda _, p=p: p) for p in ("/a.wav", "/b.mp4")]
        with mock.patch.object(inside_resolve, "new_project", lambda *a: project), mock.patch.object(inside_resolve, "render", lambda *a: "Render Complete"):
            return inside_resolve.isolate(mock.MagicMock(), self.job)

    def test_場面ごとの強さで_隙間なく並べる(self):
        self.assertEqual(self.run_with(Item)["frames"], 90)
        sounds = [(row["recordFrame"], row["startFrame"], item.state["amount"]) for row, item in self.placed if row["mediaType"] == 2]
        self.assertEqual(sounds, [(1000, 0, 50), (1030, 30, 100)])

    def test_強さが設定されていなければ止まる(self):
        with self.assertRaisesRegex(RuntimeError, "声の分離を設定できません"):
            self.run_with(lambda start, frames: Item(start, frames, amount=1))

    def test_長さが違えば止まる(self):
        with self.assertRaisesRegex(RuntimeError, "位置が違います"):
            self.run_with(lambda start, frames: Item(start, frames - 1))
