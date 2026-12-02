"""Shared character-index operations for drafts and their keyboard preview."""


def edit_source(old_text, op, text, count, cursor=None):
    pos = len(old_text) if cursor is None else max(0, min(len(old_text), int(cursor)))
    if op in ('append', 'insert'):
        return old_text[:pos] + text + old_text[pos:], pos + len(text)
    if op == 'backspace':
        start = max(0, pos - count)
        return old_text[:start] + old_text[pos:], start
    updated = text if op == 'replace' else ''
    return updated, len(updated)
