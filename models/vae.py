import torch
import torch.nn as nn


class CNNVAE(nn.Module):

    def __init__(self, latent_dim=128):
        super().__init__()
        #Encoder
        self.encoder = nn.Sequential(
            
            nn.Conv2d(1,16,3,stride=2,padding=1),
            nn.ReLU(),
            nn.Conv2d(16,32,3,stride=2,padding=1),
            nn.ReLU(),
            nn.Conv2d(32,64,3,stride=2,padding=1),
            nn.ReLU()
        )

        self.flatten_dim = 64 * 17 * 17
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_decoder = nn.Linear(latent_dim, self.flatten_dim)

        #Decoder
        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(64,32, 3, stride=2, padding=1, output_padding=(0,1)),
            nn.ReLU(),
            nn.ConvTranspose2d(32,16, 3, stride=2, padding=1, output_padding=(0,1)),
            nn.ReLU(),
            nn.ConvTranspose2d( 16,1, 3, stride=2, padding=1, output_padding=0),
            nn.Sigmoid()
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self,x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        z = self.reparameterize(mu, logvar)

        x = self.fc_decoder(z)
        x = x.view( -1, 64, 17, 17)
        reconstruction = self.decoder(x)
        return reconstruction, mu, logvar

    
    def vae_loss( recon, x, mu, logvar):

        recon_loss = nn.functional.mse_loss( recon, x, reduction='sum')
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2)- logvar.exp())
        total_loss = recon_loss + kl_loss
        return total_loss
    

    

    

    

    

    

    

    


    