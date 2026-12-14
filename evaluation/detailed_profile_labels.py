"""Labels for block and functional scopes shared by both entry points."""


def within(name):
    def predicate(stack):
        # Only direct operations in this scope are attributed to its functional
        # skip joins or upsampling. Child modules keep their own attribution.
        return bool(stack and stack[-1]['scope'].name == name)
    return predicate


def under(name):
    return lambda stack: any(call['scope'].name == name for call in stack)


def add_block_label(classify):
    def labels(name, kind):
        result = classify(name, kind)
        kind_lower = kind.lower()
        name_tail = name.rsplit('.', 1)[-1].lower()
        if name_tail == 'cross_attn' or 'crossattention' in kind_lower:
            result['block'] = 'Cross-Attention'
        elif name_tail == 'self_attn' or 'selfattention' in kind_lower:
            result['block'] = 'Self-Attention'
        elif any(token in kind_lower for token in ('attention', 'attn')):
            result['block'] = 'Attention'
        elif 'rrdb' in kind_lower or 'residualinresidual' in kind_lower:
            result['block'] = 'RRDB'
        elif kind_lower in ('basicblock', 'bottleneck', 'resblock') or 'residual' in kind_lower:
            result['block'] = 'Residual Block'
        elif 'block' in kind_lower or 'decoderlayer' in kind_lower or 'encoderlayer' in kind_lower:
            result['block'] = kind
        return result
    return labels
