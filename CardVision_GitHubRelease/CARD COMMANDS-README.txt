cd C:(filepath for where you downloaded the CardVision folder)
----------------------------------------------------------------------
py camera_test.py (this was used to detect cards based on still images. Solidified before movign to video detection)
----------------------------------------------------------------------
py card_detection.py (this was used to test the template matching function in images saved in the captured_cards folder. I left some examples in the folder, but you can feel free to try on your own!)
----------------------------------------------------------------------
py card_detection_live.py (this is the final implimentation. Pressing h goes through the live counting function as seen in the demo video in my presentation. 
I opted to go for live video over playback as I thought it would be more impressive to count live, though post processing would have definitley been better for the framerate.)
----------------------------------------------------------------------
General reccomendations- 
I reccomend trying between 4-8 cards. The more cards added, the bigger the hit on live processing. I also reccomend a neutral background, with a straight down agnle for the cards. In my video I have
a blue background against the cards, too bright (white) backgrounds blend in too much with card boundaries while too dark (black) backgrounds make the card backs flare up in brightness when 
flipped (too high contrast).
If there are any issues in operation feel free to contact me @ austinstanczyk@oakland.edu. Enjoy!