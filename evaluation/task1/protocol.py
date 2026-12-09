"""Build the image-only, global-context and ordered-block prompts."""


def build_content(item, variant, asset, image_blocks):
    text = asset['template']
    if variant == 'ordering-global':
        text = text.format(context=item.get('global_annotation', ''))
    elif variant == 'ordering-block':
        text = text.strip()

    content = [{'type': 'text', 'text': text}]
    if variant == 'ordering-block':
        content.extend(image_blocks(item['block_images']))
        content.append({'type': 'text', 'text': asset['block_separator']})
    content.extend(image_blocks(item['shuffled_images']))
    return content
