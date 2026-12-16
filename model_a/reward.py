from original_reward import arithmetic_reward, parse_answer
INSTRUCTION = 'Solve the expression. For one operation give only the final integer line. For multiple operations follow the matching example. Use place value for multiplication. Keep zero terms and use plain digits. End with FINAL: and the integer, without commas.'
EXAMPLES = []

def messages(expression):
    chat = [{'role':'system','content':INSTRUCTION}]
    for question,reply in EXAMPLES:
        chat.append({'role':'user','content':question})
        chat.append({'role':'assistant','content':reply})
    chat.append({'role':'user','content':expression})
    return chat
