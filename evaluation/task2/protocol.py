"""Build progress prompts with the event description and five presented images."""


def build_content(item, asset, image_blocks):
    text = asset['template'].strip()
    context = item.get('global_annotation', '')
    if context:
        text += asset['context_suffix'].format(context=context.strip())
    return [{'type': 'text', 'text': text}, *image_blocks(item['shuffled_images'])]
