A seller uploads a bill (photo or PDF) or forwards the merchant's order email, plus photos of the product. The system answers one question: can we trust this listing? If yes, it publishes the listing. Buyers can search and buy.
Seller uploads bill + product photos
   -> [1] Extract fields (merchant, date, order ID, item, price)
   -> [2] Check the date is within the allowed window for that category
   -> [3] Duplicate check (same bill used before?)
   -> [4] Authenticity check (forged bill? valid DKIM email?)
   -> [5] Match the product photos to the bill's item
   -> Risk score -> auto-approve / human review / reject
   -> Listing goes live, buyers search it
