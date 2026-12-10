"""Measure realtime reply stages on the serving process's monotonic clock."""
import time


class ReplyTiming:
    def __init__(self):
        self.marks = {}
        self.input_item = None

    def observe(self, event, *, pcm=False):
        kind = 'response.output_audio.delta' if pcm else event.get('type')
        now = time.monotonic()
        if kind == 'input_audio_buffer.speech_stopped':
            self.marks = {'stop': now}
            self.input_item = event.get('item_id')
            return
        if 'stop' not in self.marks:
            return
        if kind == 'conversation.item.input_audio_transcription.completed':
            if self.input_item is not None and event.get('item_id') != self.input_item:
                return
            self.marks.setdefault('asr', now)
        elif kind == 'response.output_text.delta':
            self.marks.setdefault('text', now)
            return
        elif kind == 'response.output_audio.delta':
            if 'pcm' in self.marks:
                return
            self.marks['pcm'] = now
        else:
            return
        if 'pcm' not in self.marks:
            return
        fields = {'stop_to_asr_ms': ('stop', 'asr'), 'stop_to_text_ms': ('stop', 'text'),
                  'text_to_pcm_ms': ('text', 'pcm'), 'stop_to_pcm_ms': ('stop', 'pcm')}
        return dict(type='demo.server_timing', **{
            label: round((self.marks[end] - self.marks[start]) * 1000, 1)
            for label, (start, end) in fields.items()
            if start in self.marks and end in self.marks
        })
