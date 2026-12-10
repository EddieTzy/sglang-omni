"""Insertion-only TTS markup validation shared by live chat and replay."""
import re

LOCAL_PAIRS = {'soft', 'whisper', 'emphasis', 'stress', 'forceful', 'slow', 'fast'}
LOCAL_TOKEN = re.compile(r'\[[^\[\]\r\n]*\]|<[^<>\r\n]*>')


def validate_local_dialogue(original, tagged):
    """Accept insertion-only markup, with exact source text and balanced local tags."""
    if not isinstance(tagged, str) or len(tagged) > len(original) + 600:
        raise ValueError('句内标注格式或长度无效。')
    pos = cursor = 0
    stack, tags = [], []
    while pos < len(tagged):
        match = LOCAL_TOKEN.match(tagged, pos)
        token = match[0] if match else None
        # A bracket or angle expression already in the original is literal source.
        if token and not original.startswith(token, cursor):
            if token.startswith('['):
                if not re.fullmatch(r"[A-Za-z][^\[\]<>\r\n]{0,119}", token[1:-1]):
                    raise ValueError('句内方括号指导须为简短英文描述，且不得含嵌套标记。')
            else:
                closing = token.startswith('</')
                name = token[2:-1] if closing else token[1:-1]
                if name not in LOCAL_PAIRS:
                    raise ValueError('含未支持的句内成对标签。')
                if closing:
                    if not stack or stack.pop() != name:
                        raise ValueError('句内标签未正确闭合。')
                else:
                    stack.append(name)
            if (0 < cursor < len(original) and original[cursor-1].isascii()
                    and original[cursor].isascii() and original[cursor-1].isalnum()
                    and original[cursor].isalnum()):
                raise ValueError('句内标签不能插在单词中间。')
            tags.append(token)
            if len(tags) > 8:
                raise ValueError('句内标签过多，请仅标注必要位置。')
            pos = match.end()
            continue
        if cursor >= len(original) or tagged[pos] != original[cursor]:
            raise ValueError('句内标注改变了原台词，必须保留原词、标点和空格。')
        pos += 1
        cursor += 1
    if cursor != len(original) or stack:
        raise ValueError('句内标注遗漏了原台词或标签未闭合。')
    return tags



def normalize_local_spacing(original, tagged):
    """Remove only extra whitespace adjoining inserted tags; preserve source text."""
    if not isinstance(tagged, str):
        return tagged
    output = []
    cursor = pos = 0
    after_tag = False
    while pos < len(tagged):
        match = LOCAL_TOKEN.match(tagged, pos)
        if match and not original.startswith(match[0], cursor):
            output.append(match[0])
            after_tag = True
            pos = match.end()
            continue
        char = tagged[pos]
        if cursor < len(original) and char == original[cursor]:
            output.append(char)
            cursor += 1
            after_tag = False
        elif char.isspace():
            next_pos = pos
            while next_pos < len(tagged) and tagged[next_pos].isspace():
                next_pos += 1
            next_tag = LOCAL_TOKEN.match(tagged, next_pos)
            if not after_tag and not (next_tag and not original.startswith(next_tag[0], cursor)):
                return tagged
        else:
            return tagged
        pos += 1
    return ''.join(output) if cursor == len(original) else tagged
