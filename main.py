import os
from dotenv import load_dotenv


import dspy


def init_environment():

    load_dotenv(override=False)


def main():

    print("Hello from dsp-learn!")

    init_environment()

    model_name = os.getenv("LLM_MODEL_NAME")
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")

    # dspy.LM(
    #     model: str,
    #     api_key: str | None = None,
    #     api_base: str | None = None,
    #     api_version: str | None = None,
    #     temperature: float = 0.0,
    #     max_tokens: int = 1000,
    #     top_p: float = 1.0,
    #     n: int = 1,
    #     stop: list[str] | None = None,
    #     presence_penalty: float = 0.0,
    #     frequency_penalty: float = 0.0,
    #     cache: bool = True,
    #     timeout: float | None = None,
    #     **kwargs
    # )

    llm = dspy.LM(model=model_name, api_key=api_key, api_base=base_url)

    dspy.configure(lm=llm)

    # Define a module (ChainOfThought) and assign it a signature (return an answer, given a question).
    qa = dspy.ChainOfThought("question -> answer")

    # Run with the default LM configured with `dspy.configure` above.
    response = qa(question="What is the capital of Tamilnadu in India?")
    print(response.answer)

    sig = dspy.Signature(
        "question:str  -> answer:float", instructions="Do the calculation properly."
    )
    llm_query = dspy.Predict(sig)

    response = llm_query(question="What is 5 multiplied by 6? ")

    print(response.answer)


if __name__ == "__main__":
    main()
