import time
import torch

def generate_response(
    system_prompt,
    user_prompt,
    max_new_tokens=128
):

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    model_inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        add_special_tokens=False
    )

    model_inputs = model_inputs.to(DEVICE)

    input_token_count = model_inputs["input_ids"].shape[1]

    # Measure generation latency.

    torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():

        model_outputs = generation_model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )

    torch.cuda.synchronize()

    inference_time = time.perf_counter() - start_time

    # Extract only newly generated tokens.

    generated_tokens = model_outputs[0][input_token_count:]

    output_token_count = len(generated_tokens)

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    tokens_per_second = output_token_count / inference_time

    return {
        "response": response,
        "inference_time": inference_time,
        "input_tokens": input_token_count,
        "output_tokens": output_token_count,
        "tokens_per_second": tokens_per_second
    }


def retrieve_passages(question, passages, top_k=3):

    if len(passages) == 0:

        return {
            "passages": [],
            "retrieval_time": 0.0
        }

    passage_texts = []

    for passage in passages:

        passage_texts.append(passage["text"])


    # Measure retrieval latency.

    torch.cuda.synchronize()

    start_time = time.perf_counter()


    # Generate normalized embeddings.

    question_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True,
        convert_to_tensor=True
    )

    passage_embeddings = embedding_model.encode(
        passage_texts,
        normalize_embeddings=True,
        convert_to_tensor=True,
        show_progress_bar=False
    )


    # Calculate cosine similarity.

    similarity_scores = torch.matmul(
        passage_embeddings,
        question_embedding
    )


    # Select the highest-scoring passages.

    number_to_retrieve = min(top_k, len(passages))

    ranked_scores, ranked_indices = torch.topk(
        similarity_scores,
        k=number_to_retrieve
    )

    retrieved_passages = []

    for rank in range(number_to_retrieve):

        passage_index = ranked_indices[rank].item()

        similarity_score = ranked_scores[rank].item()

        retrieved_passage = passages[passage_index].copy()

        retrieved_passage["rank"] = rank + 1

        retrieved_passage["similarity_score"] = similarity_score

        retrieved_passages.append(retrieved_passage)


    torch.cuda.synchronize()

    retrieval_time = time.perf_counter() - start_time

    return {
        "passages": retrieved_passages,
        "retrieval_time": retrieval_time
    }

