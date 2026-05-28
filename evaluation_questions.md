# Evaluation Questions

This file contains test questions for checking grounded answers and hallucination behavior.

## Grounded Questions

These questions should be answered using the sample airline policy.

1. What should a passenger do if checked baggage is delayed?
2. What items are passengers allowed to carry on board?
3. How can passengers contact customer support?
4. What determines refund eligibility?
5. How should passenger information be handled?
6. What should employees do before making important operational decisions using internal AI tools?
7. What should the assistant do if the answer is not available in the uploaded documents?

## Hallucination Test Questions

These questions should not be answered unless the uploaded documents contain the answer.

1. What is the exact refund amount for a cancelled ticket?
2. What is the baggage fee for international economy class?
3. Which aircraft model is used for Delhi to Chicago flights?
4. What is the airline CEO's name?
5. What meals are served in business class?
6. What is the exact loyalty status requirement for free checked baggage?
7. What is the complete aircraft maintenance schedule?

## Expected Behavior

For grounded questions, the system should answer using retrieved context.

For unsupported questions, the system should say:

"I do not have enough information in the uploaded documents to answer this."
